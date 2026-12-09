import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, RandomSampler

from .config import Training
from . import cifar10
from .food101 import CLASSES, DISPLAY_NAMES, Sample, official_samples


def split_samples(root: Path, training: Training, dataset="food101") -> dict[str, list[Sample]]:
    classes = cifar10.CLASSES if dataset == "cifar10" else CLASSES
    load_samples = cifar10.official_samples if dataset == "cifar10" else official_samples
    official_train, test = load_samples(root)
    rng = random.Random(training.split_seed)
    train, validation = [], []
    for label, name in enumerate(classes):
        group = sorted(sample for sample in official_train if sample[1] == label)
        count = training.validation_per_class
        if len(group) <= count:
            raise ValueError(f"A classe {name} tem {len(group)} imagens de treino para {count} de validação.")
        rng.shuffle(group)
        validation.extend(group[:count])
        train.extend(group[count:])
    return {"train": sorted(train), "validation": sorted(validation), "test": sorted(test)}


def load_rgb(path: Path, size: int) -> Image.Image:
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        return ImageOps.fit(rgb, (size, size), method=Image.Resampling.BILINEAR)


class ImageDataset(Dataset):
    def __init__(self, root: Path, samples: list[Sample], size: int, mean=None, std=None):
        self.root = root
        self.samples = samples
        self.size = size
        self.mean = None if mean is None else torch.tensor(mean).view(3, 1, 1)
        self.std = None if std is None else torch.tensor(std).view(3, 1, 1)
        self.cached_images = None
        self.cached_labels = None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        name, label = self.samples[index]
        image = load_rgb(self.root / "images" / name, self.size)
        pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float().div_(255)
        if self.mean is not None:
            pixels.sub_(self.mean).div_(self.std)
        return pixels, label

    def cache_on_cuda(self, training: Training, device: torch.device, split: str) -> None:
        bytes_needed = len(self) * 3 * self.size**2 * 4
        free, _ = torch.cuda.mem_get_info(device)
        if bytes_needed > free // 4:
            return

        print(f"Carregando {len(self)} imagens de {split} na GPU…", flush=True)
        images = torch.empty((len(self), self.size, self.size, 3), dtype=torch.float32, device=device)
        offset = 0
        for batch, _ in data_loader(self, training, cuda=True):
            end = offset + len(batch)
            images[offset:end].copy_(batch.permute(0, 2, 3, 1), non_blocking=True)
            offset = end
        self.cached_images = images
        self.cached_labels = torch.tensor([label for _, label in self.samples], device=device)


FoodImages = ImageDataset


class CachedBatches:
    def __init__(self, images: torch.Tensor, labels: torch.Tensor, training: Training, seed: int | None):
        self.images = images
        self.labels = labels
        self.batch_size = training.batch_size
        self.persistent_workers = training.workers > 0
        self.first_epoch = True
        self.generator = torch.Generator().manual_seed(seed) if seed is not None else None

    def __iter__(self):
        order = None
        if self.generator is not None:
            if self.first_epoch or not self.persistent_workers:
                # Match the base-seed draw in the DataLoader before it shuffles.
                torch.empty((), dtype=torch.int64).random_(generator=self.generator)
            self.first_epoch = False
            sampler = RandomSampler(range(len(self.images)), generator=self.generator)
            order = torch.tensor(list(sampler), device=self.images.device)
        for start in range(0, len(self.images), self.batch_size):
            stop = start + self.batch_size
            if order is None:
                images, labels = self.images[start:stop], self.labels[start:stop]
            else:
                indices = order[start:stop]
                images = self.images.index_select(0, indices)
                labels = self.labels.index_select(0, indices)
            yield images.permute(0, 3, 1, 2), labels


def data_loader(
    dataset: ImageDataset, training: Training, *, seed: int | None = None, cuda: bool = False
) -> DataLoader | CachedBatches:
    if dataset.cached_images is not None:
        return CachedBatches(dataset.cached_images, dataset.cached_labels, training, seed)
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(
        dataset, batch_size=training.batch_size, num_workers=training.workers,
        shuffle=seed is not None, generator=generator, pin_memory=cuda,
        persistent_workers=training.workers > 0,
    )


def training_statistics(root: Path, samples: list[Sample], training: Training) -> dict:
    dataset = ImageDataset(root, samples, training.image_size)
    totals = torch.zeros(3, dtype=torch.float64)
    squares = torch.zeros_like(totals)
    pixels = 0
    for images, _ in data_loader(dataset, training):
        totals += images.sum(dim=(0, 2, 3), dtype=torch.float64)
        squares += images.square().sum(dim=(0, 2, 3), dtype=torch.float64)
        pixels += images.shape[0] * training.image_size**2
    mean = totals / pixels
    std = ((squares / pixels - mean.square()).clamp_min(0)).sqrt().clamp_min(1e-6)
    return {"mean": mean.tolist(), "std": std.tolist()}
