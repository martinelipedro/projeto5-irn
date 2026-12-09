from pathlib import Path
from statistics import mean, stdev

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import load_rgb
from .experiment import Experiment
from .storage import atomic_path, read_json, write_csv
from .training import Hyperparameters, predict_logits, run_directory, seed_model


def evaluate(experiment: Experiment) -> None:
    output = experiment.output
    classes = experiment.classes
    selection_file = output / "selection.json"
    if not selection_file.is_file():
        raise ValueError("Execute sweep antes de avaliar o teste oficial.")
    selection = read_json(selection_file)
    selected = [*selection["cnns"], selection["mlp"]]
    finalists = [entry["model"] for entry in selection["cnns"]]
    search = experiment.config.search
    seeds = (*search.seeds, search.final_seed)

    for entry in selected:
        spec = experiment.config.model(entry["model"])
        hyperparameters = Hyperparameters(entry["learning_rate"], entry["weight_decay"])
        for seed in seeds:
            experiment.run(spec, hyperparameters, seed)

    test = experiment.dataset("test")
    image_names, labels = zip(*test.samples)
    labels = np.asarray(labels)
    details, summary, predictions, paired = [], [], [], []
    macro_scores, class_scores, saved_logits = [], [], []
    matrices = {}
    for entry in selected:
        name = entry["model"]
        spec = experiment.config.model(name)
        hyperparameters = Hyperparameters(entry["learning_rate"], entry["weight_decay"])
        accuracies, by_seed = [], {}
        model_logits = []
        matrix = np.zeros((len(classes), len(classes)), dtype=int)
        for seed in seeds:
            directory = run_directory(output, name, hyperparameters, seed)
            seed_model(seed)
            logits = predict_logits(
                spec, directory / "best.pt", experiment.config.training, experiment.runtime, test,
            ).numpy()
            model_logits.append(logits)
            predicted = logits.argmax(axis=1)
            by_seed[seed] = predicted
            accuracy = float(np.mean(labels == predicted))
            accuracies.append(accuracy)
            details.append({"model": name, "seed": seed, "accuracy": accuracy, "test_images": len(test)})
            seed_matrix = np.zeros_like(matrix)
            np.add.at(seed_matrix, (labels, predicted), 1)
            matrix += seed_matrix
            true_positives = seed_matrix.diagonal()
            support = seed_matrix.sum(axis=1)
            predicted_count = seed_matrix.sum(axis=0)
            precision = np.divide(
                true_positives, predicted_count, out=np.zeros(len(classes)), where=predicted_count != 0,
            )
            recall = true_positives / support
            f1 = 2 * true_positives / (support + predicted_count)
            macro_scores.append({
                "model": name, "seed": seed, "precision": float(precision.mean()),
                "recall": float(recall.mean()), "f1": float(f1.mean()),
            })
            class_scores.extend(
                {"model": name, "seed": seed, "class": label, "precision": float(p), "recall": float(r), "f1": float(f)}
                for label, p, r, f in zip(classes, precision, recall, f1, strict=True)
            )
            predictions.extend(
                {"model": name, "seed": seed, "image": image, "true": classes[actual], "predicted": classes[guess]}
                for image, actual, guess in zip(image_names, labels, predicted, strict=True)
            )
            print(f"Teste {name}, seed={seed}: {accuracy:.2%}.", flush=True)
        saved_logits.append(model_logits)
        summary.append({
            "model": name, "kind": spec.kind, "parameters": entry["parameters"],
            "test_accuracy_mean": mean(accuracies), "test_accuracy_std": stdev(accuracies),
            "learning_rate": hyperparameters.learning_rate, "weight_decay": hyperparameters.weight_decay,
            "seeds": len(seeds), "test_images_per_seed": len(test),
        })
        matrices[name] = matrix
        if name in finalists:
            paired.append(by_seed)

    first, second = finalists
    pairs = []
    for seed in seeds:
        a = paired[0][seed] == labels
        b = paired[1][seed] == labels
        pairs.append({
            "seed": seed, "cnn_a": first, "cnn_b": second,
            "both_correct": int(np.sum(a & b)), "only_a_correct": int(np.sum(a & ~b)),
            "only_b_correct": int(np.sum(~a & b)), "both_wrong": int(np.sum(~a & ~b)),
            "accuracy_a_minus_b_pp": 100 * float(a.mean() - b.mean()),
        })

    directory = output / "test"
    write_csv(directory / "metrics.csv", summary)
    write_csv(directory / "per_seed.csv", details)
    write_csv(directory / "predictions.csv", predictions)
    write_csv(directory / "paired.csv", pairs)
    write_csv(directory / "macro.csv", macro_scores)
    write_csv(directory / "scores_by_class.csv", class_scores)
    with atomic_path(directory / "logits.npz") as temporary:
        np.savez_compressed(
            temporary, logits=np.array(saved_logits), models=[entry["model"] for entry in selected],
            seeds=seeds, images=image_names, labels=labels, classes=classes,
        )
    per_class = []
    for index, label in enumerate(classes):
        recall_a = matrices[first][index, index] / matrices[first][index].sum()
        recall_b = matrices[second][index, index] / matrices[second][index].sum()
        per_class.append({
            "class": label, "cnn_a": first, "cnn_b": second, "recall_a": recall_a, "recall_b": recall_b,
            "recall_a_minus_b_pp": 100 * (recall_a - recall_b),
        })
    write_csv(directory / "per_class.csv", per_class)
    for name in finalists:
        write_csv(directory / f"confusion_{name}.csv", [
            {"true": label, **dict(zip(classes, row.tolist(), strict=True))}
            for label, row in zip(classes, matrices[name], strict=True)
        ])
    plot_confusion(directory / "confusions.png", finalists, matrices, experiment.display_names)
    plot_disagreements(
        directory / "disagreements.png", experiment.root, finalists, seeds[0],
        image_names, labels, paired[0][seeds[0]], paired[1][seeds[0]], experiment.display_names,
        32 if experiment.config.dataset == "cifar10" else 192,
    )


def plot_confusion(path: Path, finalists: list[str], matrices: dict, display_names: tuple[str, ...]) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(15, 6.5), layout="constrained")
    for ax, name in zip(axes, finalists, strict=True):
        counts = matrices[name]
        percentages = 100 * counts / counts.sum(axis=1, keepdims=True)
        image = ax.imshow(percentages, vmin=0, vmax=100, cmap="Blues")
        ax.set_title(name)
        ax.set_xticks(range(len(display_names)), display_names, rotation=45, ha="right")
        ax.set_yticks(range(len(display_names)), display_names)
        ax.set_xlabel("Classe prevista")
        ax.set_ylabel("Classe verdadeira")
        for row, column in np.ndindex(counts.shape):
            value = percentages[row, column]
            ax.text(column, row, f"{value:.0f}", ha="center", va="center",
                    color="white" if value >= 55 else "black", fontsize=8)
    figure.colorbar(image, ax=axes.tolist(), label="% das previsões por classe verdadeira", shrink=0.85)
    with atomic_path(path) as temporary:
        figure.savefig(temporary, dpi=160)
    plt.close(figure)


def plot_disagreements(path, root, finalists, seed, image_names, labels, prediction_a, prediction_b, display_names, render_size):
    a_correct, b_correct = prediction_a == labels, prediction_b == labels
    rng = np.random.default_rng(seed)
    examples = []
    for mask in (a_correct & ~b_correct, ~a_correct & b_correct):
        choices = np.flatnonzero(mask)
        if choices.size:
            examples.extend(rng.choice(choices, size=min(3, choices.size), replace=False).tolist())
    if not examples:
        return

    columns = min(3, len(examples))
    rows = (len(examples) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(3 * columns, 3.2 * rows), squeeze=False, layout="constrained")
    figure.suptitle(f"Imagens acertadas por uma só CNN (seed {seed})")
    for ax in axes.flat:
        ax.axis("off")
    for ax, index in zip(axes.flat, examples):
        ax.imshow(load_rgb(root / "images" / image_names[index], render_size), interpolation="nearest")
        ax.set_title(
            f"Real: {display_names[labels[index]]}\n"
            f"{finalists[0]}: {display_names[prediction_a[index]]}\n"
            f"{finalists[1]}: {display_names[prediction_b[index]]}",
            fontsize=9,
        )
    with atomic_path(path) as temporary:
        figure.savefig(temporary, dpi=160)
    plt.close(figure)
