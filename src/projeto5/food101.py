import hashlib
import re
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .storage import atomic_path, locked, read_json

CLASSES = (
    "spaghetti_bolognese", "spaghetti_carbonara",
    "pho", "ramen",
    "hamburger", "pulled_pork_sandwich",
    "pancakes", "waffles",
    "chocolate_cake", "red_velvet_cake",
)
DISPLAY_NAMES = (
    "Bolonhesa", "Carbonara", "Pho", "Ramen", "Hambúrguer", "Porco desfiado",
    "Panqueca", "Waffle", "Bolo chocolate", "Red velvet",
)
CLASS_INDEX = {label: index for index, label in enumerate(CLASSES)}
IMAGE_ID = re.compile(r"[a-zA-Z0-9_-]+")
ARCHIVE_URL = "https://data.vision.ee.ethz.ch/cvl/food-101.tar.gz"
ARCHIVE_MD5 = "85eeb15f3717b99a5da872d97d918f87"
Sample = tuple[str, int]


def download_archive(destination: Path) -> None:
    if destination.is_file():
        return
    print(f"Baixando o arquivo oficial do Food-101 (cerca de 5 GB) em {destination}.", flush=True)
    digest = hashlib.md5(usedforsecurity=False)
    with atomic_path(destination) as temporary, urlopen(ARCHIVE_URL, timeout=60) as response:
        downloaded = 0
        report_after = 128 * 1024**2
        with temporary.open("wb") as file:
            while chunk := response.read(8 * 1024**2):
                file.write(chunk)
                digest.update(chunk)
                downloaded += len(chunk)
                if downloaded >= report_after:
                    print(f"  {downloaded / 1024**2:,.0f} MiB baixados.", flush=True)
                    report_after = downloaded + 128 * 1024**2
        if digest.hexdigest() != ARCHIVE_MD5:
            raise ValueError("O arquivo baixado não corresponde ao checksum oficial do Food-101.")


def extract_subset(archive: Path, destination: Path) -> None:
    metadata = {"meta/train.json", "meta/test.json"}
    with tarfile.open(archive, "r|*") as source:
        for member in source:
            parts = member.name.removeprefix("./").split("/")
            if parts[0] != "food-101" or not member.isfile():
                continue
            relative = "/".join(parts[1:])
            is_image = (
                len(parts) == 4 and parts[1] == "images" and parts[2] in CLASS_INDEX
                and parts[3].endswith(".jpg") and IMAGE_ID.fullmatch(parts[3][:-4])
            )
            if relative in metadata or is_image:
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as reader, target.open("wb") as writer:
                    shutil.copyfileobj(reader, writer)


def official_samples(root: Path) -> tuple[list[Sample], list[Sample]]:
    splits = []
    for split in ("train", "test"):
        path = root / "meta" / f"{split}.json"
        if not path.is_file():
            raise ValueError(f"Metadados ausentes em {path}. Execute prepare ou indique --data.")
        metadata = read_json(path)
        samples = []
        for label, name in enumerate(CLASSES):
            entries = metadata.get(name)
            if not isinstance(entries, list) or not entries:
                raise ValueError(f"A classe {name} está ausente em {path}.")
            for entry in entries:
                prefix, separator, stem = entry.partition("/")
                if prefix != name or not separator or not IMAGE_ID.fullmatch(stem):
                    raise ValueError(f"Identificador inválido no Food-101: {entry!r}.")
                samples.append((f"{entry}.jpg", label))
        if len({name for name, _ in samples}) != len(samples):
            raise ValueError(f"Identificadores repetidos no conjunto oficial {split}.")
        splits.append(samples)
    train, test = splits
    if set(train).intersection(test):
        raise ValueError("Treino e teste oficiais têm imagens em comum.")
    return train, test


def prepare(root: Path, archive: Path | None, download: bool) -> None:
    with locked(root.parent):
        if root.is_dir():
            train, test = official_samples(root)
            check_images(root, (*train, *test))
            return
        if download:
            archive = root.parent / "food-101.tar.gz"
            download_archive(archive)
        if archive is None:
            raise ValueError("Use prepare --download ou prepare --archive CAMINHO.")
        print(f"Extraindo as dez classes de {archive}.", flush=True)
        with TemporaryDirectory(dir=root.parent, prefix=".food-101-") as temporary:
            staged = Path(temporary) / "dataset"
            extract_subset(archive, staged)
            train, test = official_samples(staged)
            check_images(staged, (*train, *test))
            staged.rename(root)


def check_images(root: Path, samples) -> None:
    for name, _ in samples:
        if not (root / "images" / name).is_file():
            raise ValueError(f"Imagem do Food-101 ausente: {name}.")
