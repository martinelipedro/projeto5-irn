"""Completa dois experimentos fatoriais de arquitetura no CIFAR-10."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from .config import load_config
from .experiment import Experiment
from .storage import locked, read_json, write_csv
from .training import Hyperparameters, Runtime, run_directory

FIXED = Hyperparameters(0.001, 0.0001)

# Cada aresta muda um componente da arquitetura.
CONTRASTS = (
    ("referencia", "profunda", "Uma para duas convoluções por estágio"),
    ("referencia", "larga", "Canais (32, 64) para (64, 128)"),
    ("referencia", "kernel_5", "Kernel 3×3 para 5×5"),
    ("referencia", "media_global", "Flatten para média global"),
    ("profunda", "residual", "Adição de atalho projetado"),
    ("referencia", "separavel", "Convolução padrão para separável"),
    ("larga", "larga_profunda", "Uma para duas convoluções na rede larga"),
    ("profunda", "larga_profunda", "Canais (32, 64) para (64, 128) na rede profunda"),
    ("profunda", "profunda_media", "Flatten para média global na rede profunda"),
    ("residual", "residual_media", "Flatten para média global na residual"),
    ("profunda_media", "residual_media", "Atalho projetado com média global"),
)


def compare(config_path: Path, data: Path, reference: Path, output: Path, runtime: Runtime):
    base = load_config(config_path)
    previous = read_json(reference / "experiment.json")
    if base.dataset != "cifar10" or json.loads(json.dumps(asdict(base))) != previous["config"]:
        raise ValueError("Use a mesma configuração do experimento de referência do CIFAR-10.")
    if runtime.describe() != previous["runtime"]:
        raise ValueError("Use o mesmo dispositivo e a mesma precisão do estudo de referência.")

    additional = (
        replace(base.model("larga"), name="larga_profunda", convs_per_stage=2),
        replace(base.model("profunda"), name="profunda_media", head="average"),
        replace(base.model("residual"), name="residual_media", head="average"),
    )
    config = replace(base, models=(*base.models, *additional))
    seeds = base.search.seeds
    values = {}
    with locked(output):
        experiment = Experiment.open(data, output, config, runtime)
        previous_stats = read_json(reference / "normalization.json")
        if experiment.splits != {
            name: [tuple(item) for item in samples] for name, samples in previous["splits"].items()
        } or experiment.normalization != previous_stats:
            raise ValueError("As partições ou a normalização diferem do estudo de referência.")

        for spec in base.models:
            for seed in seeds:
                folder = run_directory(reference, spec.name, FIXED, seed)
                values[spec.name, seed] = read_json(folder / "metrics.json")
        for spec in additional:
            for seed in seeds:
                values[spec.name, seed] = experiment.run(spec, FIXED, seed)

        write_csv(output / "por_semente.csv", [
            {
                "model": model, "seed": seed, "validation_accuracy": metrics["validation_accuracy"],
                "best_epoch": metrics["best_epoch"], "parameters": metrics["parameters"],
                "seconds": metrics["seconds"],
                "source": "nova_ablacao" if model in {spec.name for spec in additional} else "busca_original",
            }
            for (model, seed), metrics in values.items()
        ])
        write_csv(output / "contrastes.csv", [
            {
                "base": before, "variant": after, "change": change, "seed": seed,
                "validation_before": values[before, seed]["validation_accuracy"],
                "validation_after": values[after, seed]["validation_accuracy"],
                "delta_pp": 100 * (
                    values[after, seed]["validation_accuracy"] - values[before, seed]["validation_accuracy"]
                ),
                "delta_parameters": values[after, seed]["parameters"] - values[before, seed]["parameters"],
            }
            for before, after, change in CONTRASTS for seed in seeds
        ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/cifar10.json"))
    parser.add_argument("--data", type=Path, default=Path("data/cifar10"))
    parser.add_argument("--reference", type=Path, default=Path("results/cifar10"))
    parser.add_argument("--output", type=Path, default=Path("results/cifar10-ablacoes"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    compare(args.config, args.data, args.reference, args.output, Runtime.create(args.device, amp=True))


if __name__ == "__main__":
    main()
