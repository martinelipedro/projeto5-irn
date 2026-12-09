"""Compara três receitas de 60 épocas na validação do Food-101."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev

from .config import Regularization, load_config
from .experiment import Experiment
from .storage import locked, write_csv
from .training import Hyperparameters, Runtime, run_directory

SEEDS = (42, 43)
EPOCHS = 60
HYPERPARAMETERS = Hyperparameters(0.0003, 0.0001)
RECIPES = (
    ("mais_epocas", Regularization(), ("residual",)),
    ("aumento_dados", Regularization(augmentation=True), ("residual",)),
    ("regularizado", Regularization(augmentation=True, dropout=.35, cosine=True), ("residual", "larga")),
)


def study(config_path: Path, data: Path, output: Path, runtime: Runtime):
    base = load_config(config_path)
    datasets = {}
    all_rows = []
    summary = []
    with locked(output):
        for name, regularization, models in RECIPES:
            settings = replace(base.training, epochs=EPOCHS, regularization=regularization)
            config = replace(base, training=settings)
            folder = output / name
            with locked(folder):
                experiment = Experiment.open(data, folder, config, runtime)
                if not datasets:
                    datasets = experiment.datasets
                else:
                    experiment.datasets = datasets
                for model in models:
                    spec = config.model(model)
                    rows = []
                    for seed in SEEDS:
                        metrics = experiment.run(spec, HYPERPARAMETERS, seed)
                        run = run_directory(folder, model, HYPERPARAMETERS, seed)
                        with (run / "history.csv").open(encoding="utf-8", newline="") as file:
                            history = list(csv.DictReader(file))
                        best_first_25 = max(float(row["validation_accuracy"]) for row in history[:25])
                        last = history[-1]
                        rows.append({
                            "recipe": name, "model": model, "seed": seed, "best_epoch": metrics["best_epoch"],
                            "best_first_25": best_first_25, "best_validation_accuracy": metrics["validation_accuracy"],
                            "best_validation_loss": metrics["validation_loss"],
                            "last_validation_accuracy": float(last["validation_accuracy"]),
                            "last_validation_loss": float(last["validation_loss"]),
                            "last_clean_train_accuracy": metrics["clean_train_last_accuracy"],
                            "seconds": metrics["seconds"],
                        })
                    all_rows.extend(rows)
                    summary.append({
                        "recipe": name, "model": model, "seeds": len(rows),
                        "best_first_25_mean": mean(row["best_first_25"] for row in rows),
                        "best_validation_mean": mean(row["best_validation_accuracy"] for row in rows),
                        "best_validation_std": stdev(row["best_validation_accuracy"] for row in rows),
                        "mean_best_epoch": mean(row["best_epoch"] for row in rows),
                        "last_validation_mean": mean(row["last_validation_accuracy"] for row in rows),
                        "last_validation_loss_mean": mean(row["last_validation_loss"] for row in rows),
                        "last_clean_gap_mean": mean(
                            row["last_clean_train_accuracy"] - row["last_validation_accuracy"] for row in rows
                        ),
                    })
                    write_csv(output / "por_semente.csv", all_rows)
                    write_csv(output / "resumo.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/food101.json"))
    parser.add_argument("--data", type=Path, default=Path("data/food-101"))
    parser.add_argument("--output", type=Path, default=Path("results/sobreajuste"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    study(args.config, args.data, args.output, Runtime.create(args.device, amp=True))


if __name__ == "__main__":
    main()
