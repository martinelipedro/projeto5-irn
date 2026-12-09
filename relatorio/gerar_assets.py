"""Recria as tabelas e figuras a partir da execução oficial."""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

from projeto5.config import load_config
from projeto5.models import build_model, trainable_parameters

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results" / "food101"
TEST = RESULTS / "test"
ASSETS = HERE / "assets"
IMAGES = ROOT / "data" / "food-101" / "images"

MODELS = {
    "referencia": "Referência",
    "profunda": "Mais profunda",
    "larga": "Mais larga",
    "kernel_5": "Kernel 5×5",
    "media_global": "Média global",
    "residual": "Residual",
    "separavel": "Separável",
    "mlp": "MLP",
}
LABELS = (
    "Bolonhesa", "Carbonara", "Pho", "Ramen", "Hambúrguer",
    "Porco desfiado", "Panqueca", "Waffle", "Bolo de chocolate", "Red velvet",
)
CLASS_EXAMPLES = {
    "spaghetti_bolognese": "2113122.jpg",
    "spaghetti_carbonara": "2623611.jpg",
    "pho": "1384266.jpg",
    "ramen": "841121.jpg",
    "hamburger": "2312480.jpg",
    "pulled_pork_sandwich": "1955877.jpg",
    "pancakes": "1348605.jpg",
    "waffles": "351174.jpg",
    "chocolate_cake": "2824303.jpg",
    "red_velvet_cake": "1588623.jpg",
}
INK, TEAL, GOLD = "#203448", "#007F89", "#B85C25"
SEARCH_SEEDS = (42, 43)
TEST_SEEDS = (42, 43, 44)
FINALISTS = ("residual", "larga", "mlp")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#BCC6CE",
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
})


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def decimal(value, places=2):
    return f"{float(value):.{places}f}".replace(".", ",")


def percent(value):
    return decimal(100 * float(value))


def table_rows(name, rows, assets=ASSETS):
    content = "\n".join(" & ".join(cells) + r" \\" for cells in rows)
    (assets / name).write_text(content + "\n\\bottomrule\n", encoding="utf-8")


def count(value):
    return rf"\num{{{value}}}"


def photo(name):
    with Image.open(IMAGES / name) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        return ImageOps.fit(image, (230, 230), method=Image.Resampling.BILINEAR)


def save(figure, name, assets=ASSETS):
    figure.savefig(assets / f"{name}.pdf", dpi=180)
    plt.close(figure)


def class_examples(manifest):
    train_labels = dict(manifest["splits"]["train"])
    figure, axes = plt.subplots(2, 5, figsize=(7.0, 2.85), layout="constrained")
    for index, (class_name, label) in enumerate(zip(manifest["classes"], LABELS, strict=True)):
        name = f"{class_name}/{CLASS_EXAMPLES[class_name]}"
        if train_labels.get(name) != index:
            raise ValueError(f"A foto {name} deve pertencer à classe {class_name} no treino.")
        axis = axes[index % 2, index // 2]
        axis.imshow(photo(name))
        axis.set_title(label, pad=4)
        axis.axis("off")
    save(figure, "classes")


def search_figure(ranking, selection, *, assets=ASSETS, bounds=(30, 50)):
    configurations = list(dict.fromkeys(
        (row["learning_rate"], row["weight_decay"]) for row in ranking
    ))
    configurations.sort(key=lambda values: (float(values[0]), float(values[1])))
    scores = {(row["model"], row["learning_rate"], row["weight_decay"]): row for row in ranking}
    results = np.array([
        [100 * float(scores[model, *params]["validation_accuracy_mean"]) for params in configurations]
        for model in MODELS
    ])
    figure, axis = plt.subplots(figsize=(7.0, 2.75), layout="constrained")
    minimum, maximum = bounds
    axis.imshow(results, cmap="Blues", vmin=minimum, vmax=maximum, aspect="auto")
    axis.set_yticks(range(len(MODELS)), MODELS.values())
    axis.set_xticks(
        range(len(configurations)),
        [f"{decimal(lr, 4)} / {decimal(wd, 4)}" for lr, wd in configurations],
    )
    axis.set_xlabel("Taxa de aprendizado / weight decay")
    axis.tick_params(length=0)
    for row, column in np.ndindex(results.shape):
        score = results[row, column]
        axis.text(column, row, decimal(score), ha="center", va="center",
                  color="white" if score >= minimum + .665 * (maximum - minimum) else INK, fontsize=8.5)
    for entry in (*selection["cnns"], selection["mlp"]):
        row = tuple(MODELS).index(entry["model"])
        column = configurations.index((str(entry["learning_rate"]), str(entry["weight_decay"])))
        axis.add_patch(Rectangle((column - .47, row - .46), .94, .92, fill=False, lw=1.35, ec="#F1A25C"))
    save(figure, "busca", assets)


def learning_curves(selected, *, results=RESULTS, assets=ASSETS, seeds=TEST_SEEDS):
    figure, axes = plt.subplots(2, 3, figsize=(7.1, 4.45), layout="constrained", sharey="row", sharex=True)
    checkpoints = []
    for (accuracy_axis, loss_axis), entry in zip(axes.T, selected, strict=True):
        name = entry["model"]
        folder = run_folder(entry, results)
        histories = [read_csv(folder / f"seed-{seed}" / "history.csv") for seed in seeds]
        epochs = [int(row["epoch"]) for row in histories[0]]
        best = [max(history, key=lambda row: float(row["validation_accuracy"])) for history in histories]
        loss_at_best = np.mean([float(row["validation_loss"]) for row in best])
        loss_at_end = np.mean([float(history[-1]["validation_loss"]) for history in histories])
        gap_at_end = np.mean([
            float(history[-1]["train_accuracy"]) - float(history[-1]["validation_accuracy"])
            for history in histories
        ])
        checkpoints.append((
            MODELS[name], *(row["epoch"] for row in best),
            decimal(loss_at_best, 3), decimal(loss_at_end, 3), percent(gap_at_end),
        ))
        for axis, metric, scaling in ((accuracy_axis, "accuracy", 100), (loss_axis, "loss", 1)):
            for split, label, color in (("train", "Treino", GOLD), ("validation", "Validação", TEAL)):
                values = scaling * np.array([
                    [float(row[f"{split}_{metric}"]) for row in history] for history in histories
                ])
                axis.plot(epochs, values.mean(axis=0), label=label, color=color, lw=1.6)
                axis.fill_between(epochs, values.min(axis=0), values.max(axis=0), color=color, alpha=.13, lw=0)
            axis.grid(axis="y", color="#E3E8EC")
            axis.set_axisbelow(True)
        accuracy_axis.scatter(
            [int(row["epoch"]) for row in best], [100 * float(row["validation_accuracy"]) for row in best],
            facecolors="white", edgecolors=TEAL, linewidths=1, s=16, zorder=4,
        )
        accuracy_axis.set(title=MODELS[name], ylim=(20, 104))
        accuracy_axis.yaxis.set_major_locator(MultipleLocator(20))
        loss_axis.set(xlabel="Época", xlim=(1, epochs[-1]), ylim=(0, None))
        loss_axis.set_xticks([1, *range(5, epochs[-1] + 1, 5)])
    axes[0, 0].set_ylabel("Acurácia (%)")
    axes[1, 0].set_ylabel("Entropia cruzada")
    axes[0, -1].legend(loc="center right", frameon=False)
    save(figure, "aprendizagem", assets)
    table_rows("treinamento.tex", checkpoints, assets)


def run_folder(entry, results=RESULTS):
    return results / "runs" / entry["model"] / f"lr-{entry['learning_rate']}_wd-{entry['weight_decay']}"


def architecture_costs(
    manifest, ranking, *, config_path=ROOT / "configs" / "food101.json", results=RESULTS, seeds=SEARCH_SEEDS
):
    models = load_config(config_path).models
    resolution = manifest["config"]["training"]["image_size"]
    example = torch.zeros(1, 3, resolution, resolution)
    costs = {}
    torch.set_num_threads(2)
    with torch.inference_mode():
        for spec in models:
            model = build_model(spec, resolution, len(LABELS))
            operations = []

            def count_macs(layer, _input, output):
                if isinstance(layer, nn.Conv2d):
                    terms = layer.in_channels // layer.groups * np.prod(layer.kernel_size)
                else:
                    terms = layer.in_features
                operations.append(output.numel() * terms)

            for layer in model.modules():
                if isinstance(layer, (nn.Conv2d, nn.Linear)):
                    layer.register_forward_hook(count_macs)
            model(example)
            costs[spec.name] = (trainable_parameters(model), sum(operations))
    times = {model: [] for model in MODELS}
    for row in ranking:
        for seed in seeds:
            path = run_folder(row, results) / f"seed-{seed}" / "metrics.json"
            times[row["model"]].append(json.loads(path.read_text())["seconds"])
    return costs, times


def architecture_analysis(manifest, ranking):
    costs, times = architecture_costs(manifest, ranking)
    grouped = {model: [row for row in ranking if row["model"] == model] for model in MODELS}
    score = lambda row: 100 * float(row["validation_accuracy_mean"])
    fixed = {
        model: next(row for row in rows if (row["learning_rate"], row["weight_decay"]) == ("0.0003", "0.0001"))
        for model, rows in grouped.items()
    }
    baseline = score(fixed["referencia"])
    table_rows("arquiteturas.tex", [
        (
            MODELS[name], decimal(score(fixed[name])),
            decimal(score(fixed[name]) - baseline), decimal(score(rows[0])),
            count(costs[name][0]), decimal(costs[name][1] / 1_000_000), decimal(np.median(times[name]), 1),
        )
        for name, rows in grouped.items()
    ])

    figure, axes = plt.subplots(1, 2, figsize=(7.1, 2.9), layout="constrained", sharey=True)
    order = list(MODELS)[::-1]
    for y, name in enumerate(order):
        best = score(grouped[name][0])
        axes[0].plot([score(fixed[name]), best], [y, y], color="#B2BFC8", lw=1.5)
        axes[0].scatter(best, y, color=TEAL, s=27, zorder=2, label="Melhor ajuste" if y == 0 else None)
        axes[0].scatter(score(fixed[name]), y, facecolors="none", edgecolors=INK, s=51, zorder=3,
                        label="Ajuste comum" if y == 0 else None)
        for duration in times[name]:
            axes[1].scatter(duration, y, color=INK, s=8, alpha=.4)
        axes[1].scatter(np.median(times[name]), y, color=TEAL, marker="D", s=23, zorder=3,
                        label="Mediana" if y == 0 else None)
    axes[0].set(
        yticks=range(len(order)), yticklabels=[MODELS[name] for name in order],
        xlim=(32, 50), xlabel="Acurácia de validação (%)",
    )
    axes[1].set(xlim=(0, 51), xlabel="Tempo por treino de 25 épocas (s)")
    for axis in axes:
        axis.legend(loc="lower right", frameon=False, fontsize=7.5)
        axis.grid(axis="x", color="#E3E8EC")
        axis.set_axisbelow(True)
    save(figure, "arquiteturas")

    effects = []
    for rows in grouped.values():
        lr = [np.mean([score(row) for row in rows if row["learning_rate"] == value])
              for value in ("0.0003", "0.001")]
        decay = [np.mean([score(row) for row in rows if row["weight_decay"] == value])
                 for value in ("0.0001", "0.01")]
        effects.append((lr[1] - lr[0], decay[1] - decay[0]))
    values = np.array(effects)[::-1]
    positions = np.arange(len(order))
    figure, axis = plt.subplots(figsize=(7.1, 2.62), layout="constrained")
    axis.barh(positions - .17, values[:, 0], height=.29, label="Aumentar taxa de aprendizado", color=TEAL)
    axis.barh(positions + .17, values[:, 1], height=.29, label="Aumentar weight decay", color=GOLD)
    axis.axvline(0, color=INK, lw=.75)
    axis.set(yticks=positions, yticklabels=[MODELS[name] for name in order],
             xlabel="Variação média na acurácia de validação (p.p.)", xlim=(-11.5, 6))
    axis.legend(loc="upper left", frameon=False, fontsize=7.5)
    axis.grid(axis="x", color="#E3E8EC")
    axis.set_axisbelow(True)
    save(figure, "hiperparametros")


def test_predictions(manifest, *, test=TEST, finalists=FINALISTS, seeds=TEST_SEEDS):
    classes = {name: index for index, name in enumerate(manifest["classes"])}
    positions = {name: index for index, (name, _) in enumerate(manifest["splits"]["test"])}
    actual = np.array([label for _, label in manifest["splits"]["test"]])
    predictions = np.full((len(finalists), len(seeds), len(actual)), -1)
    for row in read_csv(test / "predictions.csv"):
        image = positions[row["image"]]
        model, seed = finalists.index(row["model"]), seeds.index(int(row["seed"]))
        if actual[image] != classes[row["true"]] or predictions[model, seed, image] >= 0:
            raise ValueError(f"Rótulo incompatível ou predição duplicada para {row['image']}")
        predictions[model, seed, image] = classes[row["predicted"]]
    if np.any(predictions < 0):
        raise ValueError("Há imagens sem predição para algum modelo e semente.")
    return list(positions), actual, predictions


def classification_metrics(actual, predictions):
    matrices = np.array([
        [np.bincount(actual * len(LABELS) + labels, minlength=len(LABELS)**2).reshape(len(LABELS), -1)
         for labels in seeds]
        for seeds in predictions
    ])
    true_positives = matrices.diagonal(axis1=-2, axis2=-1)
    predicted = matrices.sum(axis=-2)
    support = matrices.sum(axis=-1)
    precision = np.divide(true_positives, predicted, out=np.zeros_like(predicted, dtype=float), where=predicted != 0)
    recall = true_positives / support
    f1 = 2 * true_positives / (support + predicted)
    metrics = np.stack((precision, recall, f1), axis=-1)
    macro = metrics.mean(axis=2)
    table_rows("metricas_macro.tex", [
        (MODELS[model], *[
            rf"{percent(column.mean())} $\pm$ {percent(column.std(ddof=1))}" for column in scores.T
        ])
        for model, scores in zip(FINALISTS, macro, strict=True)
    ])
    means = metrics.mean(axis=1)
    table_rows("metricas_classe.tex", [
        (label, *[percent(value) for value in means[:, index, :].flat])
        for index, label in enumerate(LABELS)
    ])
    return matrices


def prediction_frequencies(matrices):
    totals = matrices.sum(axis=(1, 2))
    frequencies = 100 * totals / totals.sum(axis=1, keepdims=True)
    positions = np.arange(len(LABELS))
    figure, axis = plt.subplots(figsize=(7.1, 3.2), layout="constrained")
    for index, (model, color, marker) in enumerate(zip(FINALISTS, (TEAL, GOLD, INK), ("o", "D", "^"), strict=True)):
        axis.scatter(frequencies[index], positions + (index - 1) * .19, color=color,
                     marker=marker, s=24, label=MODELS[model], zorder=3)
    axis.axvline(10, color="#8292A2", lw=1, ls="--")
    axis.set(yticks=positions, yticklabels=LABELS, xlabel="Frequência entre todas as previsões (%)",
             xlim=(5.5, 14), ylim=(9.6, -.6))
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=7.5)
    axis.grid(axis="x", color="#E3E8EC")
    axis.set_axisbelow(True)
    save(figure, "frequencias")


def confusion_changes(matrices):
    residual, wide = matrices[:2].sum(axis=1) * 100 / matrices[0].sum(axis=(0, 2))[:, None]
    difference = wide - residual
    indices = [(row, column) for row, column in np.ndindex(difference.shape) if row != column]
    indices.sort(key=lambda pair: abs(difference[pair]), reverse=True)
    highlights = indices[:6][::-1]
    figure, axis = plt.subplots(figsize=(7.1, 2.75), layout="constrained")
    for index, pair in enumerate(highlights):
        axis.plot([residual[pair], wide[pair]], [index, index], color="#A5B0BA", lw=1.6)
        axis.scatter(residual[pair], index, s=31, color=TEAL, label="Residual" if index == 0 else None, zorder=2)
        axis.scatter(wide[pair], index, s=33, color=GOLD, marker="D", label="Mais larga" if index == 0 else None, zorder=2)
    axis.set(
        yticks=range(len(highlights)),
        yticklabels=[f"{LABELS[row]} → {LABELS[column]}" for row, column in highlights],
        xlabel="Frequência do erro (% da classe verdadeira)", xlim=(0, 30),
    )
    axis.legend(loc="upper left", frameon=False, fontsize=7.5)
    axis.grid(axis="x", color="#E3E8EC")
    axis.set_axisbelow(True)
    save(figure, "confusoes_comparadas")


def paired_bootstrap(actual, differences):
    rng = np.random.default_rng(42)
    repetitions = np.zeros((len(differences), 10000))
    for label in np.unique(actual):
        pool = np.flatnonzero(actual == label)
        samples = rng.choice(pool, size=(repetitions.shape[1], len(pool)), replace=True)
        repetitions += differences[:, samples].sum(axis=-1)
    return np.quantile(repetitions * 100 / len(actual), (.025, .975), axis=1).T


def paired_intervals(actual, predictions):
    correct = predictions == actual
    comparisons = ((1, 0), (1, 2), (0, 2))
    values = correct.mean(axis=1)
    differences = np.array([values[first] - values[second] for first, second in comparisons])
    limits = paired_bootstrap(actual, differences)
    means = 100 * differences.mean(axis=-1)
    by_seed = np.array([100 * (correct[first].mean(axis=1) - correct[second].mean(axis=1))
                        for first, second in comparisons])
    titles = [f"{MODELS[first_name]} − {MODELS[second_name]}"
              for first_name, second_name in ((FINALISTS[a], FINALISTS[b]) for a, b in comparisons)]
    table_rows("intervalos.tex", [
        (title.replace("−", r"$-$"), decimal(avg), decimal(lower), decimal(upper))
        for title, avg, (lower, upper) in zip(titles, means, limits, strict=True)
    ])
    figure, axis = plt.subplots(figsize=(7.1, 2.0), layout="constrained")
    positions = np.arange(len(titles))
    axis.axvline(0, color="#9CA8B1", lw=.9)
    axis.errorbar(means, positions, xerr=[means - limits[:, 0], limits[:, 1] - means],
                  color=TEAL, fmt="o", ms=5, capsize=3, label="Média e faixa de 95%")
    for index, scores in enumerate(by_seed):
        axis.scatter(scores, np.full(len(scores), index + .14), marker="|", s=42, color=GOLD,
                     label="Diferenças por semente" if index == 0 else None)
    axis.set(yticks=positions, yticklabels=titles, ylim=(2.44, -.38),
             xlabel="Diferença de acurácia no teste (p.p.)")
    axis.legend(loc="upper right", frameon=False, fontsize=7.4)
    axis.grid(axis="x", color="#E3E8EC")
    axis.set_axisbelow(True)
    save(figure, "intervalos")


def test_examples(names, actual, predictions):
    seed_predictions = predictions[:, 0]
    correct = seed_predictions == actual
    rng = np.random.default_rng(42)
    groups = (np.all(correct, axis=0), correct[0] & correct[1] & ~correct[2], ~np.any(correct, axis=0))
    figure, axes = plt.subplots(3, 3, figsize=(7.05, 6.05), layout="constrained")
    for axes_row, group in zip(axes, groups, strict=True):
        labels = rng.choice(np.unique(actual[group]), size=3, replace=False)
        for axis, label in zip(axes_row, labels, strict=True):
            index = rng.choice(np.flatnonzero(group & (actual == label)))
            axis.imshow(photo(names[index]))
            lines = [f"Real   {LABELS[actual[index]]}"]
            lines += [f"{MODELS[model]}   {LABELS[prediction]}"
                      for model, prediction in zip(FINALISTS, seed_predictions[:, index], strict=True)]
            axis.set_title("\n".join(lines), fontsize=7.5, pad=3)
            axis.axis("off")
    save(figure, "exemplos_teste")


def confusion_figure(classes):
    short_labels = (*LABELS[:8], "Chocolate", "Red velvet")
    figure, axes = plt.subplots(1, 2, figsize=(7.25, 3.5), layout="constrained")
    for axis, name in zip(axes, ("residual", "larga"), strict=True):
        rows = read_csv(TEST / f"confusion_{name}.csv")
        matrix = np.array([[int(row[label]) for label in classes] for row in rows])
        values = 100 * matrix / matrix.sum(axis=1, keepdims=True)
        image = axis.imshow(values, cmap="Blues", vmin=0, vmax=100)
        axis.set_xticks(range(len(classes)), short_labels, rotation=53, ha="right", fontsize=7.2)
        axis.set_yticks(range(len(classes)), short_labels, fontsize=7.2)
        axis.set_title(MODELS[name], pad=6, fontweight="bold")
        axis.set_xlabel("Classe prevista")
        axis.tick_params(length=0, pad=2.5)
        for row, column in np.ndindex(values.shape):
            value = values[row, column]
            axis.text(column, row, f"{value:.0f}", ha="center", va="center", fontsize=7.4,
                      color="white" if value >= 64 else INK)
    axes[0].set_ylabel("Classe verdadeira")
    figure.colorbar(image, ax=axes, label="% da classe verdadeira", shrink=.76, pad=.018)
    save(figure, "matrizes")


def disagreement_examples(classes):
    display = dict(zip(classes, LABELS, strict=True))
    rows = read_csv(TEST / "predictions.csv")
    by_model = {
        model: {row["image"]: row for row in rows if row["model"] == model and row["seed"] == "42"}
        for model in ("residual", "larga")
    }
    rng = np.random.default_rng(42)
    figure, axes = plt.subplots(2, 3, figsize=(6.8, 4.05), layout="constrained")
    for index, (winner, other) in enumerate((("residual", "larga"), ("larga", "residual"))):
        candidates = [
            image for image, row in by_model[winner].items()
            if row["true"] == row["predicted"] and by_model[other][image]["predicted"] != row["true"]
        ]
        for axis, name in zip(axes[index], rng.choice(candidates, size=3, replace=False), strict=True):
            correct = by_model[winner][name]["true"]
            incorrect = by_model[other][name]["predicted"]
            axis.imshow(photo(name))
            axis.set_title(f"{display[correct]}\n{MODELS[other]} previu {display[incorrect]}", fontsize=8.1, pad=4)
            axis.axis("off")
    save(figure, "desacordos")


def tables(manifest, ranking, selected):
    topologies = {entry["model"]: entry["parameters"] for entry in ranking}
    architectures = {
        "referencia": ("32, 64", r"Uma convolução $3\times3$", "Flatten"),
        "profunda": ("32, 64", r"Duas convoluções $3\times3$", "Flatten"),
        "larga": ("64, 128", r"Uma convolução $3\times3$", "Flatten"),
        "kernel_5": ("32, 64", r"Uma convolução $5\times5$", "Flatten"),
        "media_global": ("32, 64", r"Uma convolução $3\times3$", "Média espacial"),
        "residual": ("32, 64", r"Duas convoluções $3\times3$ e atalho", "Flatten"),
        "separavel": ("32, 64", r"\textit{Depthwise} $3\times3$ e filtro $1\times1$", "Flatten"),
        "mlp": ("128, 64", "Duas camadas densas após achatar a entrada", "Linear"),
    }
    table_rows("parametros.tex", [
        (MODELS[model], *architectures[model], count(topologies[model]))
        for model in MODELS
    ])
    table_rows("particoes.tex", [
        (name, count(len(manifest["splits"][key]) // len(LABELS)), count(len(manifest["splits"][key])))
        for name, key in (("Treino", "train"), ("Validação", "validation"), ("Teste oficial", "test"))
    ])
    by_seed = {(row["model"], row["seed"]): row["accuracy"] for row in read_csv(TEST / "per_seed.csv")}
    metrics = {row["model"]: row for row in read_csv(TEST / "metrics.csv")}
    test_rows = []
    for entry in selected:
        name = entry["model"]
        row = metrics[name]
        label = f"CNN {MODELS[name].lower()}" if row["kind"] == "cnn" else MODELS[name]
        avg = percent(row["test_accuracy_mean"])
        if name == "larga":
            avg = rf"\textbf{{{avg}}}"
        test_rows.append((
            label, *(percent(by_seed[name, str(seed)]) for seed in (42, 43, 44)),
            avg, percent(row["test_accuracy_std"]), count(row["parameters"]),
        ))
    table_rows("teste.tex", test_rows)
    table_rows("pareado.tex", [
        (
            row["seed"], count(row["both_correct"]), count(row["only_a_correct"]),
            count(row["only_b_correct"]), count(row["both_wrong"]),
            decimal(-float(row["accuracy_a_minus_b_pp"])),
        )
        for row in read_csv(TEST / "paired.csv")
    ])


def regularization_study():
    study = ROOT / "results" / "sobreajuste"
    summary_file = study / "resumo.csv"
    if not summary_file.is_file():
        return
    summary = read_csv(summary_file)
    if len(summary) != 4:
        return

    names = {
        ("mais_epocas", "residual"): ("Residual original", INK, "-"),
        ("aumento_dados", "residual"): ("Residual com aumento", TEAL, "-"),
        ("regularizado", "residual"): ("Residual regularizada", GOLD, "-"),
        ("regularizado", "larga"): ("Mais larga regularizada", GOLD, "--"),
    }
    figure, axes = plt.subplots(1, 2, figsize=(7, 2.8), layout="constrained", sharex=True)
    table = []
    for row in summary:
        label, color, line = names[row["recipe"], row["model"]]
        folder = study / row["recipe"] / "runs" / row["model"] / "lr-0.0003_wd-0.0001"
        histories = [read_csv(folder / f"seed-{seed}" / "history.csv") for seed in SEARCH_SEEDS]
        epochs = [int(value["epoch"]) for value in histories[0]]
        for axis, metric, rate in zip(axes, ("validation_accuracy", "validation_loss"), (100, 1), strict=True):
            mean_curve = rate * np.mean([[float(entry[metric]) for entry in history] for history in histories], axis=0)
            axis.plot(epochs, mean_curve, label=label, color=color, linestyle=line, lw=1.5)
        table.append((
            label, percent(row["best_first_25_mean"]), percent(row["best_validation_mean"]),
            decimal(row["mean_best_epoch"], 1), decimal(row["last_validation_loss_mean"], 3),
            percent(row["last_clean_gap_mean"]),
        ))
    for axis in axes:
        axis.axvline(25, color="#8997A4", lw=.8, ls=":")
        axis.set(xticks=[1, 10, 25, 40, 50, 60], xlim=(1, 60), xlabel="Época")
        axis.grid(axis="y", color="#E3E8EC")
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Acurácia de validação (%)")
    axes[1].set_ylabel("Entropia cruzada de validação")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
    save(figure, "sobreajuste")
    table_rows("sobreajuste.tex", table)


def main():
    ASSETS.mkdir(exist_ok=True)
    manifest = json.loads((RESULTS / "experiment.json").read_text())
    selection = json.loads((RESULTS / "selection.json").read_text())
    ranking = read_csv(RESULTS / "ranking.csv")
    selected = [*selection["cnns"], selection["mlp"]]
    tables(manifest, ranking, selected)
    class_examples(manifest)
    search_figure(ranking, selection)
    architecture_analysis(manifest, ranking)
    learning_curves(selected)
    confusion_figure(manifest["classes"])
    disagreement_examples(manifest["classes"])
    names, actual, predictions = test_predictions(manifest)
    matrices = classification_metrics(actual, predictions)
    prediction_frequencies(matrices)
    confusion_changes(matrices)
    paired_intervals(actual, predictions)
    test_examples(names, actual, predictions)
    regularization_study()


if __name__ == "__main__":
    main()
