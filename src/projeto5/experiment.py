import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean, stdev

from . import cifar10, training
from .config import Config, ModelSpec
from .data import CLASSES, DISPLAY_NAMES, FoodImages, Sample, split_samples, training_statistics
from .storage import read_json, write_csv, write_json
from .training import Hyperparameters, Runtime, run_directory


@dataclass
class Experiment:
    root: Path
    output: Path
    config: Config
    runtime: Runtime
    splits: dict[str, list[Sample]]
    normalization: dict
    datasets: dict[str, FoodImages] = field(default_factory=dict)

    @property
    def classes(self):
        return cifar10.CLASSES if self.config.dataset == "cifar10" else CLASSES

    @property
    def display_names(self):
        return cifar10.DISPLAY_NAMES if self.config.dataset == "cifar10" else DISPLAY_NAMES

    @classmethod
    def open(cls, root: Path, output: Path, config: Config, runtime: Runtime):
        splits = split_samples(root, config.training, config.dataset)
        saved_config = asdict(config)
        if config.dataset == "food101":
            del saved_config["dataset"]
        if config.training.regularization is None:
            del saved_config["training"]["regularization"]
        snapshot = {
            "classes": cifar10.CLASSES if config.dataset == "cifar10" else CLASSES,
            "config": saved_config, "runtime": runtime.describe(),
            "splits": splits,
        }
        snapshot = json.loads(json.dumps(snapshot))
        manifest = output / "experiment.json"
        if manifest.exists():
            existing = read_json(manifest)
            if existing != snapshot:
                raise ValueError(
                    f"{output} foi iniciada com outra configuração, dispositivo ou divisão. "
                    "Use a configuração original ou outro --output."
                )
        else:
            write_json(manifest, snapshot)
            sizes = ", ".join(f"{name}={len(records)}" for name, records in splits.items())
            print(f"Imagens: {sizes}. Dispositivo: {runtime.device}.", flush=True)

        stats_path = output / "normalization.json"
        if stats_path.exists():
            stats = read_json(stats_path)
        else:
            print("Calculando média e desvio-padrão nas imagens de treino…", flush=True)
            stats = training_statistics(root, splits["train"], config.training)
            write_json(stats_path, stats)
        return cls(root, output, config, runtime, splits, stats)

    def dataset(self, split: str) -> FoodImages:
        if split not in self.datasets:
            settings = self.config.training
            images = FoodImages(self.root, self.splits[split], settings.image_size, **self.normalization)
            if self.runtime.device.type == "cuda":
                images.cache_on_cuda(settings, self.runtime.device, split)
            self.datasets[split] = images
        return self.datasets[split]

    def run(self, spec: ModelSpec, hyperparameters: Hyperparameters, seed: int) -> dict:
        directory = run_directory(self.output, spec.name, hyperparameters, seed)
        if training.finished(directory):
            print(f"Reutilizando {directory.relative_to(self.output)}.", flush=True)
            return read_json(directory / "metrics.json")
        print(f"Treinando {directory.relative_to(self.output)}.", flush=True)
        return training.train(
            spec, hyperparameters, seed, self.config.training, self.runtime,
            self.dataset("train"), self.dataset("validation"), directory,
        )


def sweep(experiment: Experiment) -> None:
    config = experiment.config
    if sum(spec.kind == "cnn" for spec in config.models) < 2:
        raise ValueError("A busca precisa de pelo menos duas topologias de CNN.")
    if sum(spec.kind == "mlp" for spec in config.models) != 1:
        raise ValueError("Configure uma MLP para a comparação.")

    results = []
    for spec in config.models:
        for lr, wd in config.search.grid():
            hyperparameters = Hyperparameters(lr, wd)
            runs = [experiment.run(spec, hyperparameters, seed) for seed in config.search.seeds]
            accuracies = [run["validation_accuracy"] for run in runs]
            results.append({
                "model": spec.name, "kind": spec.kind,
                "learning_rate": lr, "weight_decay": wd, "parameters": runs[0]["parameters"],
                "validation_accuracy_mean": mean(accuracies),
                "validation_accuracy_std": stdev(accuracies) if len(accuracies) > 1 else None,
                "seeds": len(accuracies),
            })

    results.sort(key=lambda entry: (
        -entry["validation_accuracy_mean"], entry["parameters"], entry["model"],
        entry["learning_rate"], entry["weight_decay"],
    ))
    cnn1 = next(entry for entry in results if entry["kind"] == "cnn")
    cnn2 = next(entry for entry in results if entry["kind"] == "cnn" and entry["model"] != cnn1["model"])
    mlp = next(entry for entry in results if entry["kind"] == "mlp")
    write_csv(experiment.output / "ranking.csv", results)
    write_json(experiment.output / "selection.json", {"cnns": [cnn1, cnn2], "mlp": mlp})
    print(f"Finalistas pela validação: {cnn1['model']} e {cnn2['model']}.", flush=True)
