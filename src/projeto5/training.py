import math
import random
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from .config import ModelSpec, Training
from .data import CLASSES, FoodImages, data_loader
from .models import build_model, trainable_parameters
from .storage import atomic_path, write_csv, write_json


@dataclass(frozen=True)
class Runtime:
    device: torch.device
    amp: bool

    @classmethod
    def create(cls, target: str, amp: bool):
        device = torch.device(target)
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("CUDA indisponível. Verifique o PyTorch e o driver NVIDIA, ou use --device cpu.")
            index = 0 if device.index is None else device.index
            if index >= torch.cuda.device_count():
                raise ValueError(f"A GPU cuda:{index} não está disponível.")
            return cls(torch.device("cuda", index), amp)
        if device.type != "cpu" or device.index is not None:
            raise ValueError("Use --device cuda, cuda:N ou cpu.")
        return cls(device, False)

    def describe(self) -> dict:
        return {
            "device": str(self.device),
            "amp": self.amp,
            "gpu": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
            "torch": str(torch.__version__),
        }


@dataclass(frozen=True)
class Hyperparameters:
    learning_rate: float
    weight_decay: float

    def __post_init__(self):
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("A taxa de aprendizado deve ser positiva e finita.")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("O weight decay deve ser não negativo e finito.")

    @property
    def directory(self) -> str:
        return f"lr-{float(self.learning_rate)}_wd-{float(self.weight_decay)}"


def run_directory(output: Path, model: str, hyperparameters: Hyperparameters, seed: int) -> Path:
    return output / "runs" / model / hyperparameters.directory / f"seed-{seed}"


def finished(directory: Path) -> bool:
    return all((directory / name).is_file() for name in ("best.pt", "history.csv", "metrics.json"))


def seed_model(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def model_on_device(spec: ModelSpec, settings: Training, runtime: Runtime) -> nn.Module:
    dropout = settings.regularization.dropout if settings.regularization else 0.0
    model = build_model(spec, settings.image_size, len(CLASSES), dropout=dropout)
    if runtime.device.type == "cuda" and spec.kind == "cnn":
        return model.to(device=runtime.device, memory_format=torch.channels_last)
    return model.to(runtime.device)


def augment_batch(images: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    draws = torch.rand((7, len(images)), device=images.device, generator=generator)
    flip, angle, scale, shift_x, shift_y, contrast, brightness = draws.unbind()
    angle = (2 * angle - 1) * math.radians(12)
    scale = 0.80 + 0.20 * scale
    cosine, sine = angle.cos() * scale, angle.sin() * scale
    direction = torch.where(flip < .5, -1.0, 1.0)
    transform = torch.stack((
        cosine * direction, -sine, (2 * shift_x - 1) * .12,
        sine * direction, cosine, (2 * shift_y - 1) * .12,
    ), dim=1).view(-1, 2, 3)
    grid = F.affine_grid(transform, images.shape, align_corners=False)
    image = F.grid_sample(images, grid, padding_mode="reflection", align_corners=False)
    image = image * (.85 + .30 * contrast[:, None, None, None])
    image += (2 * brightness[:, None, None, None] - 1) * .18
    return image.contiguous(memory_format=torch.channels_last)


def run_epoch(model, batches, runtime: Runtime, optimizer=None, scaler=None, *, augmentation=None) -> dict:
    training = optimizer is not None
    model.train(training)
    loss_fn = nn.CrossEntropyLoss()
    total_loss = torch.zeros((), device=runtime.device)
    correct = torch.zeros((), dtype=torch.int64, device=runtime.device)
    samples = 0
    with torch.set_grad_enabled(training):
        for images, labels in batches:
            images = images.to(runtime.device, non_blocking=True)
            labels = labels.to(runtime.device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
                if augmentation is not None:
                    images = augment_batch(images, augmentation)
            with torch.autocast(runtime.device.type, dtype=torch.float16, enabled=runtime.amp):
                logits = model(images)
                loss = loss_fn(logits, labels)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            samples += len(labels)
            total_loss += loss.detach().float() * len(labels)
            correct += (logits.detach().argmax(dim=1) == labels).sum()
    if not samples:
        raise ValueError("O conjunto de imagens está vazio.")
    loss = total_loss.item() / samples
    if not math.isfinite(loss):
        raise ValueError("A perda ficou não finita.")
    return {"loss": loss, "accuracy": correct.item() / samples, "samples": samples}


def train(
    spec: ModelSpec,
    hyperparameters: Hyperparameters,
    seed: int,
    settings: Training,
    runtime: Runtime,
    train_data: FoodImages,
    validation_data: FoodImages,
    directory: Path,
) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metrics.json").unlink(missing_ok=True)
    seed_model(seed)
    model = model_on_device(spec, settings, runtime)
    optimizer = AdamW(model.parameters(), lr=hyperparameters.learning_rate, weight_decay=hyperparameters.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=runtime.amp)
    regularization = settings.regularization
    augmentation = (
        torch.Generator(device=runtime.device).manual_seed(seed)
        if regularization and regularization.augmentation else None
    )
    scheduler = (
        CosineAnnealingLR(optimizer, T_max=max(1, settings.epochs - 1), eta_min=.05 * hyperparameters.learning_rate)
        if regularization and regularization.cosine else None
    )
    cuda = runtime.device.type == "cuda"
    training_batches = data_loader(train_data, settings, seed=seed, cuda=cuda)
    validation_batches = data_loader(validation_data, settings, cuda=cuda)
    history = []
    best = None
    best_weights = None
    started = perf_counter()
    for epoch in range(1, settings.epochs + 1):
        training = run_epoch(model, training_batches, runtime, optimizer, scaler, augmentation=augmentation)
        validation = run_epoch(model, validation_batches, runtime)
        entry = {
            "epoch": epoch,
            "train_loss": training["loss"],
            "train_accuracy": training["accuracy"],
            "validation_loss": validation["loss"],
            "validation_accuracy": validation["accuracy"],
        }
        if scheduler is not None:
            entry["learning_rate"] = optimizer.param_groups[0]["lr"]
            if epoch < settings.epochs:
                scheduler.step()
        history.append(entry)
        if best is None or entry["validation_accuracy"] > best["validation_accuracy"]:
            best = entry
            best_weights = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        print(f"  época {epoch:2d}/{settings.epochs}  val={validation['accuracy']:.2%}", flush=True)

    with atomic_path(directory / "best.pt") as temporary:
        torch.save(best_weights, temporary)
    write_csv(directory / "history.csv", history)
    metrics = {
        "model": spec.name, "seed": seed,
        "learning_rate": hyperparameters.learning_rate, "weight_decay": hyperparameters.weight_decay,
        "parameters": trainable_parameters(model), "best_epoch": best["epoch"],
        "validation_accuracy": best["validation_accuracy"], "validation_loss": best["validation_loss"],
        "seconds": perf_counter() - started,
    }
    if regularization is not None:
        clean_train = data_loader(train_data, settings, cuda=cuda)
        metrics["clean_train_last_accuracy"] = run_epoch(model, clean_train, runtime)["accuracy"]
    write_json(directory / "metrics.json", metrics)
    return metrics


def pilot(spec: ModelSpec, settings: Training, runtime: Runtime, dataset: FoodImages, steps: int) -> dict:
    seed_model(settings.split_seed)
    cuda = runtime.device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(runtime.device)
    model = model_on_device(spec, settings, runtime)
    optimizer = AdamW(model.parameters(), lr=0.001)
    scaler = torch.amp.GradScaler("cuda", enabled=runtime.amp)
    batches = data_loader(dataset, settings, seed=settings.split_seed, cuda=cuda)
    augmentation = (
        torch.Generator(device=runtime.device).manual_seed(settings.split_seed)
        if settings.regularization and settings.regularization.augmentation else None
    )
    started = perf_counter()
    result = run_epoch(model, islice(batches, steps), runtime, optimizer, scaler, augmentation=augmentation)
    seconds = perf_counter() - started
    return {
        "model": spec.name, "batch_size": settings.batch_size, "images": result["samples"],
        "seconds": seconds, "images_per_second": result["samples"] / seconds,
        "gpu_peak_mib": torch.cuda.max_memory_allocated(runtime.device) / 1024**2 if cuda else None,
    }


@torch.inference_mode()
def predict_logits(spec: ModelSpec, checkpoint: Path, settings: Training, runtime: Runtime, dataset: FoodImages):
    model = model_on_device(spec, settings, runtime)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    predictions = []
    batches = data_loader(dataset, settings, cuda=runtime.device.type == "cuda")
    for images, _ in batches:
        images = images.to(runtime.device, non_blocking=True)
        with torch.autocast(runtime.device.type, dtype=torch.float16, enabled=runtime.amp):
            logits = model(images)
        predictions.append(logits.to(device="cpu", dtype=torch.float32))
    return torch.cat(predictions)


def predict(spec: ModelSpec, checkpoint: Path, settings: Training, runtime: Runtime, dataset: FoodImages):
    return predict_logits(spec, checkpoint, settings, runtime, dataset).argmax(dim=1).tolist()
