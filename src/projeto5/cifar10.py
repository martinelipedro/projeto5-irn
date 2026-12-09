import hashlib
import re
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .food101 import Sample
from .storage import atomic_path, locked, read_json, write_json

CLASSES = ("cat", "dog", "deer", "horse", "automobile", "truck", "airplane", "ship", "bird", "frog")
DISPLAY_NAMES = ("Gato", "Cachorro", "Cervo", "Cavalo", "Automóvel", "Caminhão", "Avião", "Navio", "Pássaro", "Sapo")
ORIGINAL_CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
ARCHIVE_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
ARCHIVE_MD5 = "c32a1d4ab5d03f1284b67883e8d87530"
TRAIN_BATCHES = tuple(f"data_batch_{i}.bin" for i in range(1, 6))
TEST_BATCH = "test_batch.bin"


def verify_archive(archive):
    with archive.open("rb") as source:
        actual = hashlib.file_digest(source, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()
    if actual != ARCHIVE_MD5:
        raise ValueError("O arquivo não corresponde ao checksum oficial do CIFAR-10.")


def download_archive(destination):
    if destination.is_file():
        return
    print(f"Baixando CIFAR-10 em {destination}…", flush=True)
    with atomic_path(destination) as temporary, urlopen(ARCHIVE_URL, timeout=60) as response:
        with temporary.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024**2)
        verify_archive(temporary)


def convert_archive(archive, destination):
    import numpy as np
    from PIL import Image

    batches = {}
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            filename = member.name.removeprefix("./").removeprefix("cifar-10-batches-bin/")
            if member.isfile() and filename in (*TRAIN_BATCHES, TEST_BATCH):
                if filename in batches or member.size != 10_000 * 3073:
                    raise ValueError(f"Tamanho ou nome duplicado no lote {filename}.")
                with source.extractfile(member) as content:
                    batches[filename] = np.frombuffer(content.read(), dtype=np.uint8).reshape(10_000, 3073)

    for split, filenames in (("train", TRAIN_BATCHES), ("test", (TEST_BATCH,))):
        entries = []
        for batch_number, filename in enumerate(filenames, start=1):
            for index, record in enumerate(batches[filename]):
                class_name = ORIGINAL_CLASSES[int(record[0])]
                relative = f"{split}/{class_name}/{batch_number}-{index:04d}.png"
                path = destination / "images" / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                pixels = record[1:].reshape(3, 32, 32).transpose(1, 2, 0)
                Image.fromarray(pixels).save(path, compress_level=1)
                entries.append((relative, CLASSES.index(class_name)))
        expected = 5_000 if split == "train" else 1_000
        if np.bincount([label for _, label in entries]).tolist() != [expected] * len(CLASSES):
            raise ValueError(f"Distribuição oficial inesperada no conjunto {split}.")
        write_json(destination / "meta" / f"{split}.json", entries)


def official_samples(root: Path) -> tuple[list[Sample], list[Sample]]:
    parts = []
    for split in ("train", "test"):
        path = root / "meta" / f"{split}.json"
        if not path.is_file():
            raise ValueError(f"Metadados ausentes em {path}. Execute prepare --dataset cifar10.")
        samples = []
        for name, label in read_json(path):
            if not isinstance(label, int) or not 0 <= label < len(CLASSES):
                raise ValueError(f"Classe inválida no CIFAR-10: {label}.")
            expected = rf"{split}/{CLASSES[label]}/[1-5]-[0-9]{{4}}\.png"
            if not re.fullmatch(expected, name):
                raise ValueError(f"Identificador inválido no CIFAR-10: {name}.")
            samples.append((name, label))
        if len({name for name, _ in samples}) != len(samples):
            raise ValueError(f"Identificadores repetidos no conjunto oficial {split}.")
        parts.append(samples)
    return parts[0], parts[1]


def prepare(root: Path, archive: Path | None, download: bool):
    with locked(root.parent):
        if root.is_dir():
            train, test = official_samples(root)
            for name, _ in (*train, *test):
                if not (root / "images" / name).is_file():
                    raise ValueError(f"Imagem do CIFAR-10 ausente: {name}.")
            return
        if download:
            archive = root.parent / "cifar-10-binary.tar.gz"
            download_archive(archive)
        if archive is None:
            raise ValueError("Use prepare --dataset cifar10 --download ou indique --archive.")
        verify_archive(archive)
        print("Convertendo os lotes oficiais em PNG sem perdas…", flush=True)
        with TemporaryDirectory(dir=root.parent, prefix=".cifar10-") as temporary:
            staged = Path(temporary) / "dataset"
            convert_archive(archive, staged)
            staged.rename(root)
