import json
import math
import re
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path


@dataclass(frozen=True)
class Regularization:
    augmentation: bool = False
    dropout: float = 0.0
    cosine: bool = False

    def __post_init__(self):
        if not isinstance(self.augmentation, bool) or not isinstance(self.cosine, bool):
            raise ValueError("augmentation e cosine devem ser booleanos.")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout deve estar entre 0 (inclusive) e 1 (exclusive).")


@dataclass(frozen=True)
class Training:
    image_size: int = 96
    batch_size: int = 128
    epochs: int = 25
    workers: int = 4
    split_seed: int = 42
    validation_per_class: int = 75
    regularization: Regularization | None = None

    def __post_init__(self):
        if not all(isinstance(value, int) for name, value in asdict(self).items() if name != "regularization"):
            raise ValueError("As opções de treino devem ser inteiros.")
        if min(self.image_size, self.batch_size, self.epochs, self.validation_per_class) < 1:
            raise ValueError("Resolução, lote, épocas e exemplos de validação devem ser positivos.")
        if min(self.workers, self.split_seed) < 0:
            raise ValueError("workers e split_seed devem ser não negativos.")


@dataclass(frozen=True)
class Search:
    learning_rates: tuple[float, ...]
    weight_decays: tuple[float, ...]
    seeds: tuple[int, ...]
    final_seed: int

    def __post_init__(self):
        for values, name in (
            (self.learning_rates, "learning_rates"),
            (self.weight_decays, "weight_decays"),
        ):
            if not values or len(set(values)) != len(values):
                raise ValueError(f"{name} precisa conter valores distintos.")
            if any(not math.isfinite(value) or value < 0 for value in values):
                raise ValueError(f"Valor inválido em {name}.")
        if 0 in self.learning_rates:
            raise ValueError("As taxas de aprendizado devem ser positivas.")
        all_seeds = (*self.seeds, self.final_seed)
        if not self.seeds or len(set(all_seeds)) != len(all_seeds):
            raise ValueError("Informe sementes distintas para a busca e para a etapa final.")
        if any(not isinstance(seed, int) or not 0 <= seed < 2**32 for seed in all_seeds):
            raise ValueError("As sementes devem ser inteiros entre 0 e 2³² − 1.")

    def grid(self):
        return product(self.learning_rates, self.weight_decays)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    kind: str = "cnn"
    channels: tuple[int, ...] = (32, 64)
    convs_per_stage: int = 1
    kernel_size: int = 3
    head: str = "flatten"
    block: str = "standard"
    hidden: tuple[int, ...] = (128, 64)

    def __post_init__(self):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", self.name):
            raise ValueError(f"Nome de modelo inválido: {self.name!r}")
        if self.kind not in {"cnn", "mlp"}:
            raise ValueError(f"Tipo de modelo inválido: {self.kind}")
        if self.head not in {"flatten", "average"}:
            raise ValueError(f"Tipo de saída inválido: {self.head}")
        if self.block not in {"standard", "residual", "separable"}:
            raise ValueError(f"Bloco convolucional inválido: {self.block}")
        sizes = (*self.channels, *self.hidden, self.convs_per_stage, self.kernel_size)
        if any(not isinstance(size, int) or size < 1 for size in sizes):
            raise ValueError(f"As dimensões de {self.name} devem ser inteiros positivos.")
        if self.kind == "cnn" and (not self.channels or self.kernel_size % 2 == 0):
            raise ValueError(f"{self.name} exige canais e um kernel de tamanho ímpar.")
        if self.block == "residual" and self.convs_per_stage < 2:
            raise ValueError(f"O bloco residual de {self.name} exige ao menos duas convoluções.")


@dataclass(frozen=True)
class Config:
    training: Training
    search: Search
    models: tuple[ModelSpec, ...]
    dataset: str = "food101"

    def model(self, name: str) -> ModelSpec:
        for spec in self.models:
            if spec.name == name:
                return spec
        raise ValueError(f"Modelo desconhecido: {name}. Disponíveis: {', '.join(spec.name for spec in self.models)}.")


def load_config(path: Path) -> Config:
    raw = json.loads(path.read_text(encoding="utf-8"))
    dataset = raw.get("dataset", "food101")
    if dataset not in {"food101", "cifar10"}:
        raise ValueError("dataset deve ser food101 ou cifar10.")
    if raw["training"].get("regularization") is not None:
        raw["training"]["regularization"] = Regularization(**raw["training"]["regularization"])
    training = Training(**raw["training"])
    search_options = raw["search"]
    for field in ("learning_rates", "weight_decays", "seeds"):
        search_options[field] = tuple(search_options[field])
    search = Search(**search_options)
    models = []
    for options in raw["models"]:
        for field in ("channels", "hidden"):
            if field in options:
                options[field] = tuple(options[field])
        models.append(ModelSpec(**options))
    names = {spec.name for spec in models}
    if len(names) != len(models):
        raise ValueError("Os nomes dos modelos devem ser distintos.")
    for spec in models:
        if spec.kind == "cnn" and training.image_size < 2 ** len(spec.channels):
            raise ValueError(f"Resolução insuficiente para os estágios de {spec.name}.")
    return Config(training, search, tuple(models), dataset)
