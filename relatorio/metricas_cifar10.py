"""Figuras de erros, métricas de probabilidade e comparações com a MLP."""

from collections import defaultdict
from statistics import mean

from gerar_assets import (
    GOLD, INK, MODELS, TEAL, decimal, paired_bootstrap, percent, save, table_rows, test_predictions,
)
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from PIL import Image

from projeto5.cifar10 import DISPLAY_NAMES

BIN_EDGES = np.linspace(0, 1, 11)
COLORS = (TEAL, GOLD, INK)
MARKERS = ("o", "D", "^")


def model_bar_panels(names, panels, height, filename, assets):
    figure, grid = plt.subplots(1, len(panels), figsize=(7.1, height), squeeze=False,
                                sharey=True, layout="constrained")
    axes = grid[0]
    positions = np.arange(len(names))
    for axis, (values, labels, ticks, xlabel) in zip(axes, panels, strict=True):
        bars = axis.barh(positions, values, height=.48, color=COLORS)
        axis.bar_label(bars, labels=labels, padding=4, fontsize=8.5, color=INK)
        axis.set(xlim=(0, ticks[-1]), xticks=ticks, xlabel=xlabel)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#E3E8EC")
        axis.tick_params(axis="y", length=0)
    axes[0].set(yticks=positions, yticklabels=[MODELS[name] for name in names],
                ylim=(len(names) - .5, -.5))
    save(figure, filename, assets)


def model_overview(metrics, names, assets):
    accuracy = [float(metrics[name]["test_accuracy_mean"]) for name in names]
    parameters = [int(metrics[name]["parameters"]) for name in names]
    panels = [
        ([100 * value for value in accuracy], [f"{percent(value)}%" for value in accuracy],
         np.arange(0, 101, 25), "Acurácia média de teste (%)"),
        ([value / 1000 for value in parameters], [f"{value:,}".replace(",", " ") for value in parameters],
         np.arange(0, 501, 100), "Parâmetros treináveis (mil)"),
    ]
    model_bar_panels(names, panels, 2.05, "acuracia_parametros", assets)


def model_training_time(names, times, assets):
    panel = (times, [f"{decimal(value, 1)} s" for value in times],
             MaxNLocator(nbins=4).tick_values(0, 1.18 * max(times)), "Mediana do tempo de treino (s)")
    model_bar_panels(names, [panel], 1.62, "custo_cnn_mlp", assets)


def confidence_bins(confidence, correct):
    indices = np.searchsorted(BIN_EDGES[1:-1], confidence, side="right")
    counts = np.bincount(indices, minlength=10)
    sums = np.bincount(indices, weights=confidence, minlength=10)
    hits = np.bincount(indices, weights=correct, minlength=10)
    occupied = counts > 0
    return counts[occupied], sums[occupied] / counts[occupied], hits[occupied] / counts[occupied]


def probability_metrics(logits, actual, predictions, names, assets):
    shifted = logits.astype(np.float64) - logits.max(axis=-1, keepdims=True)
    exp_scores = np.exp(shifted)
    denominator = exp_scores.sum(axis=-1, keepdims=True)
    probabilities = exp_scores / denominator
    labels = actual[None, None, :, None]
    correct = predictions == actual
    top_three = np.argsort(-logits, axis=-1, kind="stable")[..., :3]
    hits_top_three = (top_three == labels).any(axis=-1)
    true_prob = np.take_along_axis(probabilities, labels, axis=-1)[..., 0]
    true_score = np.take_along_axis(shifted, labels, axis=-1)[..., 0]
    nll = np.log(denominator[..., 0]) - true_score
    brier = np.square(probabilities).sum(axis=-1) - 2 * true_prob + 1
    confidence = probabilities.max(axis=-1)

    rows = []
    figure, (accuracy_axis, frequency_axis) = plt.subplots(1, 2, figsize=(7.0, 2.92), layout="constrained")
    accuracy_axis.plot([0, 1], [0, 1], color="#9DA7B0", lw=.85, ls="--", label="Calibração ideal")
    eces = {}
    for index, name in enumerate(names):
        errors = []
        for score, hits in zip(confidence[index], correct[index], strict=True):
            count, average, accuracy = confidence_bins(score, hits)
            errors.append(np.average(np.abs(accuracy - average), weights=count))
        eces[name] = mean(errors)
        rows.append((
            MODELS[name], percent(correct[index].mean()), percent(hits_top_three[index].mean()),
            decimal(nll[index].mean(), 4), decimal(brier[index].mean(), 4), percent(eces[name]),
        ))
        color, marker = COLORS[index], MARKERS[index]
        _, averages, accuracies = confidence_bins(confidence[index].ravel(), correct[index].ravel())
        accuracy_axis.plot(averages, accuracies, color=color, marker=marker, ms=4,
                           lw=1.1, label=MODELS[name])
        freqs, _ = np.histogram(confidence[index], bins=BIN_EDGES)
        frequency_axis.stairs(100 * freqs / freqs.sum(), 100 * BIN_EDGES, color=color, linewidth=1.3)
    accuracy_axis.set(xlabel="Confiança média declarada", ylabel="Fração de acertos",
                      xlim=(.1, 1.02), ylim=(.1, 1.02))
    frequency_axis.set(xlabel="Confiança na classe prevista (%)", ylabel="% das previsões", xlim=(10, 100))
    for axis in (accuracy_axis, frequency_axis):
        axis.grid(color="#E3E8EC")
        axis.set_axisbelow(True)
    accuracy_axis.legend(loc="upper left", frameon=False, fontsize=7.1)
    save(figure, "calibracao", assets)
    table_rows("probabilidades.tex", rows, assets)
    return {
        "TopTresResidual": percent(hits_top_three[0].mean()),
        "TopTresMLP": percent(hits_top_three[2].mean()),
        "NLLResidual": decimal(nll[0].mean(), 4),
        "NLLMLP": decimal(nll[2].mean(), 4),
        "ECEResidual": percent(eces[names[0]]),
        "ECEMLP": percent(eces["mlp"]),
    }


def paired_mlp(actual, predictions, names, assets):
    correct = predictions == actual
    cnn, mlp = correct[:2], correct[2]
    outcomes = (cnn & mlp, cnn & ~mlp, ~cnn & mlp, ~cnn & ~mlp)
    shares = np.array([outcome.mean(axis=(1, 2)) for outcome in outcomes]).T
    deltas = cnn.mean(axis=1) - mlp.mean(axis=0)
    gains = 100 * deltas.mean(axis=1)
    intervals = paired_bootstrap(actual, deltas)
    table_rows("pareado_mlp.tex", [
        (
            MODELS[name], *map(percent, shares[index]), decimal(gains[index]),
            f"[{decimal(intervals[index, 0])}, {decimal(intervals[index, 1])}]",
        )
        for index, name in enumerate(names[:2])
    ], assets)
    figure, (bars, advantage) = plt.subplots(
        1, 2, figsize=(7.1, 1.69), sharey=True, layout="constrained", gridspec_kw={"width_ratios": [3.1, 1]},
    )
    positions = np.arange(len(names) - 1)
    offsets = np.zeros(len(positions))
    labels = ("Ambas acertam", "Só a CNN acerta", "Só a MLP acerta", "Ambas erram")
    colors = ("#B1C3D0", TEAL, INK, "#E9EEF2")
    for values, label, color in zip(100 * shares.T, labels, colors, strict=True):
        bars.barh(positions, values, left=offsets, height=.48, color=color, label=label)
        for position, start, value in zip(positions, offsets, values, strict=True):
            if value >= 5:
                bars.text(start + value / 2, position, decimal(value, 1), ha="center", va="center",
                          color="white" if color in (TEAL, INK) else INK, fontsize=7.5)
        offsets += values
    bars.set(yticks=positions, yticklabels=[MODELS[name] for name in names[:2]],
             ylim=(len(positions) - .5, -.5), xlim=(0, 100), xticks=np.arange(0, 101, 25),
             xlabel="Resultados pareados (%)")
    bars.tick_params(axis="y", length=0)
    figure.legend(loc="outside upper center", ncols=4, frameon=False)
    for index, gain in enumerate(gains):
        lower, upper = intervals[index]
        advantage.errorbar(gain, index, xerr=[[gain - lower], [upper - gain]],
                           fmt=MARKERS[index], color=COLORS[index], capsize=3, markersize=4.5)
    advantage.set(xlabel="Ganho sobre a MLP (p.p.)")
    advantage.xaxis.set_major_locator(MaxNLocator(4, integer=True))
    advantage.set_axisbelow(True)
    advantage.grid(axis="x", color="#E3E8EC")
    save(figure, "comparacao_pareada_mlp", assets)
    return {
        "ApenasResidual": percent(shares[0, 1]),
        "ApenasMLP": percent(shares[0, 2]),
    }


def class_metrics(scores, names, classes, assets):
    fields = ("precision", "recall", "f1")
    grouped = defaultdict(list)
    for score in scores:
        grouped[score["model"], score["class"]].append(score)
    rates = 100 * np.array([
        [[mean(float(row[field]) for row in grouped[name, category]) for field in fields] for category in classes]
        for name in names
    ])
    table_rows("classes_metricas.tex", [
        (label, *map(decimal, rates[:, index].ravel()))
        for index, label in enumerate(DISPLAY_NAMES)
    ], assets)
    f1 = rates[:, :, 2]
    gains = f1[:2] - f1[2]
    order = np.argsort(-gains[0], kind="stable")
    positions = np.arange(len(classes))
    labels = [DISPLAY_NAMES[index] for index in order]
    figure, (absolute, relative) = plt.subplots(1, 2, figsize=(7.1, 3.08), sharey=True, layout="constrained")
    for model, name in enumerate(names):
        offset = .18 * (model - 1)
        absolute.scatter(f1[model, order], positions + offset, color=COLORS[model],
                         marker=MARKERS[model], s=22, label=MODELS[name], zorder=3)
    for model in range(len(gains)):
        values = gains[model, order]
        bars = relative.barh(positions + .16 * (2 * model - 1), values, height=.28, color=COLORS[model])
        relative.bar_label(bars, labels=[decimal(value, 1) for value in values],
                           padding=3, fontsize=6.6, color=COLORS[model])
    absolute.set(yticks=positions, yticklabels=labels, ylim=(len(positions) - .5, -.5),
                 xlim=(20, 100), xticks=np.arange(20, 101, 20), xlabel="F1 no teste (%)")
    maximum_gain = 5 * np.ceil((np.abs(gains).max() + 3) / 5)
    relative.set(xlim=(-maximum_gain if gains.min() < 0 else 0, maximum_gain),
                 xlabel="Ganho de F1 sobre a MLP (p.p.)")
    relative.axvline(0, color="#BCC6CE", lw=.8)
    for axis in (absolute, relative):
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#E3E8EC")
        axis.tick_params(axis="y", length=0)
    figure.legend(loc="outside upper center", ncols=3, frameon=False)
    save(figure, "comparacao_por_classe", assets)
    return {
        "ClasseMaiorGanho": labels[0],
        "MaiorGanhoClasse": decimal(gains[0, order[0]]),
        "ClasseMenorGanho": labels[-1],
        "MenorGanhoClasse": decimal(gains[0, order[-1]]),
    }


def confusion_rates(actual, guesses):
    matrix = np.zeros((len(DISPLAY_NAMES), len(DISPLAY_NAMES)), dtype=int)
    labels = np.broadcast_to(actual, guesses.shape)
    np.add.at(matrix, (labels.ravel(), guesses.ravel()), 1)
    return 100 * matrix / matrix.sum(axis=1, keepdims=True)


def error_label(true, predicted, arrow="→"):
    return f"{DISPLAY_NAMES[true]} {arrow} {DISPLAY_NAMES[predicted]}"


def frequent_error_pairs(rates):
    errors = rates.copy()
    np.fill_diagonal(errors, -np.inf)
    largest = np.argsort(-errors.ravel(), kind="stable")[:6]
    return [np.unravel_index(index, errors.shape) for index in largest]


def draw_error_ranking(axis, rates, limit, color, title):
    pairs = frequent_error_pairs(rates)
    values = [rates[pair] for pair in pairs]
    positions = np.arange(len(pairs))
    axis.barh(positions, values, color=color, height=.55)
    axis.set(yticks=positions, yticklabels=[error_label(*pair) for pair in pairs],
             ylim=(len(pairs) - .5, -.5), xticks=np.arange(0, limit + 1, 5), xlim=(0, limit),
             xlabel="% da classe verdadeira", title=title)
    for row, rate in zip(positions, values, strict=True):
        axis.annotate(decimal(rate), (rate, row), xytext=(3, 0), textcoords="offset points",
                      va="center", fontsize=7.5)
    axis.tick_params(axis="y", labelsize=7.5, length=0)
    axis.grid(axis="x", color="#E3E8EC")
    axis.set_axisbelow(True)
    true, predicted = pairs[0]
    pair = error_label(true, predicted, r"$\to$")
    return rf"{pair} ({decimal(values[0])}\%)"


def error_charts(actual, predictions, names, focus_pairs, assets):
    matrices = [confusion_rates(actual, guesses) for guesses in predictions]
    off_diagonal = ~np.eye(len(DISPLAY_NAMES), dtype=bool)
    largest = max(rates[off_diagonal].max() for rates in matrices)
    limit = int(5 * np.ceil((largest + 3) / 5))
    figure, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), layout="constrained")
    first = draw_error_ranking(axes[0], matrices[0], limit, COLORS[0], MODELS[names[0]])
    second = draw_error_ranking(axes[1], matrices[1], limit, COLORS[1], MODELS[names[1]])
    save(figure, "erros_cnn", assets)

    directions = [direction for pair in focus_pairs for direction in (pair, pair[::-1])]
    positions = np.arange(len(directions))
    figure, axis = plt.subplots(figsize=(7.1, 2.8), layout="constrained")
    for index, rates in enumerate(matrices[:2]):
        offset = -.17 if index == 0 else .17
        values = [rates[pair] for pair in directions]
        axis.barh(positions + offset, values, height=.29, color=COLORS[index], label=MODELS[names[index]])
        for position, rate in zip(positions + offset, values, strict=True):
            axis.annotate(decimal(rate), (rate, position), xytext=(3, 0), textcoords="offset points",
                          va="center", fontsize=7.5)
    axis.set(yticks=positions, yticklabels=[error_label(*pair) for pair in directions],
             ylim=(len(directions) - .5, -.5), xticks=np.arange(0, limit + 1, 5), xlim=(0, limit),
             xlabel="% da classe verdadeira")
    axis.tick_params(axis="y", length=0)
    axis.grid(axis="x", color="#E3E8EC")
    axis.set_axisbelow(True)
    axis.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2, frameon=False)
    save(figure, "erros_pares_cnn", assets)

    figure, (axis, ranking) = plt.subplots(
        1, 2, figsize=(7.1, 3.5), layout="constrained", gridspec_kw={"width_ratios": [1, 1.17]},
    )
    mlp = matrices[2]
    chart = axis.imshow(mlp, cmap="Blues", vmin=0, vmax=100)
    positions = np.arange(len(DISPLAY_NAMES))
    axis.set_xticks(positions, DISPLAY_NAMES, rotation=55, ha="right", fontsize=7)
    axis.set_yticks(positions, DISPLAY_NAMES, fontsize=7)
    axis.set(xlabel="Classe prevista", ylabel="Classe verdadeira", title="MLP")
    for row, column in np.ndindex(mlp.shape):
        rate = mlp[row, column]
        axis.text(column, row, f"{rate:.0f}", ha="center", va="center",
                  fontsize=7.5, color="white" if rate >= 64 else INK)
    figure.colorbar(chart, ax=axis, shrink=.7, label="% da classe verdadeira")
    pairs = frequent_error_pairs(mlp)
    positions = np.arange(len(pairs))
    for index, (rates, name) in enumerate(zip(matrices, names, strict=True)):
        ranking.scatter([rates[pair] for pair in pairs], positions + .16 * (index - 1),
                        color=COLORS[index], marker=MARKERS[index], s=23, label=MODELS[name], zorder=2)
    ranking.set(title="Erros mais frequentes da MLP",
                yticks=positions, yticklabels=[error_label(*pair) for pair in pairs],
                ylim=(len(pairs) - .5, -.5), xlim=(0, limit), xticks=np.arange(0, limit + 1, 5),
                xlabel="% da classe verdadeira")
    ranking.tick_params(axis="y", labelsize=7.2, length=0)
    ranking.set_axisbelow(True)
    ranking.grid(axis="x", color="#E3E8EC")
    figure.legend(loc="outside upper right", ncols=3, frameon=False, fontsize=7.1)
    save(figure, "erros_mlp", assets)
    worst_pair = pairs[0]
    worst_label = error_label(*worst_pair, arrow=r"$\to$")
    return {"ErroPrimeiraCNN": first, "ErroSegundaCNN": second,
            "ErroMaisFrequenteMLP": rf"{worst_label} ({decimal(mlp[worst_pair])}\%)"}


def mlp_examples(images, actual, predictions, names, image_directory, assets):
    guesses = predictions[:, 0]
    first, second, mlp = guesses == actual
    groups = (
        ("Só as duas CNNs", first & second & ~mlp),
        ("Só a MLP", ~first & ~second & mlp),
        (f"Só a {MODELS[names[0]].lower()}", first & ~second & ~mlp),
        (f"Só a {MODELS[names[1]].lower()}", ~first & second & ~mlp),
    )
    rng = np.random.default_rng(42)
    figure, axis = plt.subplots(figsize=(7.1, 4.28))
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    axis.set(xlim=(0, 710), ylim=(0, 428), aspect="equal")
    axis.axis("off")
    for column, (title, outcome) in enumerate(groups):
        x = (column + .5) * 710 / len(groups)
        axis.text(x, 416, title, ha="center", va="center", weight="bold", fontsize=9.4)
        available = np.unique(actual[outcome])
        for row, label in enumerate(rng.choice(available, size=min(3, len(available)), replace=False)):
            index = rng.choice(np.flatnonzero(outcome & (actual == label)))
            y = 350 - 129 * row
            with Image.open(image_directory / images[index]) as photo:
                axis.imshow(photo, extent=(x - 34, x + 34, y - 34, y + 34), interpolation="nearest")
            axis.text(x, y + 43, f"Real · {DISPLAY_NAMES[label]}", ha="center", va="center",
                      fontsize=8.1, weight="bold")
            for line, (name, guess) in enumerate(zip(names, guesses[:, index], strict=True)):
                correct = guess == label
                axis.text(x, y - 46 - 12 * line, f"{MODELS[name]} · {DISPLAY_NAMES[guess]}",
                          ha="center", va="center", fontsize=7.1,
                          color=TEAL if correct else INK, weight="bold" if correct else "normal")
    save(figure, "exemplos_mlp", assets)


def generate_mlp_analysis(manifest, selected, test, assets, image_directory):
    names = tuple(row["model"] for row in selected)
    images, actual, predictions = test_predictions(manifest, test=test, finalists=names)
    values = {}
    scores_file = test / "logits.npz"
    if scores_file.is_file():
        with np.load(scores_file) as store:
            if (
                tuple(store["models"]) != names or tuple(store["seeds"]) != (42, 43, 44)
                or tuple(store["images"]) != tuple(images) or not np.array_equal(store["labels"], actual)
                or tuple(store["classes"]) != tuple(manifest["classes"])
            ):
                raise ValueError("Os escores exportados não usam a mesma ordem das previsões do teste.")
            logits = store["logits"]
        if not np.isfinite(logits).all() or not np.array_equal(logits.argmax(axis=-1), predictions):
            raise ValueError("Os escores exportados divergem das previsões salvas.")
        values.update(probability_metrics(logits, actual, predictions, names, assets))
    values.update(paired_mlp(actual, predictions, names, assets))
    mlp_examples(images, actual, predictions, names, image_directory, assets)
    (assets / "mlp_valores.tex").write_text(
        "\n".join(rf"\newcommand{{\{key}}}{{{value}}}" for key, value in values.items()) + "\n",
        encoding="utf-8",
    )
