"""Gera as figuras e tabelas do estudo completo no CIFAR-10."""

import json
from pathlib import Path
from shutil import copyfile
from statistics import mean, median, stdev

from gerar_assets import (
    GOLD, INK, MODELS, ROOT, TEAL, architecture_costs, count, decimal, learning_curves, paired_bootstrap, percent, read_csv,
    run_folder, save, search_figure, table_rows, test_predictions,
)
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
import numpy as np
from PIL import Image

from metricas_cifar10 import class_metrics, error_charts, generate_mlp_analysis, model_overview, model_training_time
from projeto5.ablacoes_cifar10 import CONTRASTS, FIXED
from projeto5.cifar10 import CLASSES, DISPLAY_NAMES

RESULTS = ROOT / "results" / "cifar10"
ABLATIONS = ROOT / "results" / "cifar10-ablacoes"
TEST = RESULTS / "test"
ASSETS = Path(__file__).resolve().parent / "cifar10" / "assets"
IMAGES = ROOT / "data" / "cifar10" / "images"
PAIRS = (("cat", "dog"), ("deer", "horse"), ("automobile", "truck"))
DISPLAY = dict(zip(CLASSES, DISPLAY_NAMES, strict=True))
MODEL_NAMES = {
    **MODELS, "larga_profunda": "Larga e profunda",
    "profunda_media": "Profunda + média", "residual_media": "Residual + média",
}
CLASS_EXAMPLES = {
    "cat": "2-9913.png",
    "dog": "5-4358.png",
    "deer": "3-5767.png",
    "horse": "3-5679.png",
    "automobile": "4-0516.png",
    "truck": "1-7276.png",
    "airplane": "4-0913.png",
    "ship": "5-9697.png",
    "bird": "1-7275.png",
    "frog": "5-4696.png",
}


def draw_photo(axis, filename, title):
    with Image.open(IMAGES / filename) as image:
        axis.imshow(image, interpolation="nearest")
    axis.set_title(title, pad=4, fontsize=8)
    axis.axis("off")


def sample_gallery(manifest):
    train_labels = dict(manifest["splits"]["train"])
    figure, axes = plt.subplots(2, 5, figsize=(7.0, 2.7), layout="constrained")
    for index, class_name in enumerate(CLASSES):
        filename = f"train/{class_name}/{CLASS_EXAMPLES[class_name]}"
        if train_labels.get(filename) != index:
            raise ValueError(f"A foto {filename} deve estar na classe {class_name} no treino.")
        draw_photo(axes[index % 2, index // 2], filename, DISPLAY[class_name])
    save(figure, "classes", ASSETS)


def draw_map_stack(axis, x, y, size, colors):
    offset = 3.8
    depth = offset * (len(colors) - 1)
    for index, color in enumerate(colors):
        shift = offset * index - depth / 2
        corner = (x - size / 2 + shift, y - size / 2 - shift)
        axis.add_patch(Rectangle(corner, size, size, facecolor=color, edgecolor=TEAL, lw=.75, zorder=3))
    left, bottom = corner
    grid = np.linspace(0, size, 5)[1:-1]
    axis.vlines(left + grid, bottom, bottom + size, color=TEAL, alpha=.19, lw=.4, zorder=4)
    axis.hlines(bottom + grid, left, left + size, color=TEAL, alpha=.19, lw=.4, zorder=4)
    half_width = (size + depth) / 2
    return x - half_width, x + half_width


def draw_unit_column(axis, x, y, offsets, color, *, vector=False, truncated=False):
    for offset in offsets:
        if vector:
            axis.add_patch(Rectangle((x - 3.4, y + offset - 2.7), 6.8, 5.4,
                                     facecolor="white", edgecolor=color, lw=.8, zorder=3))
        else:
            axis.scatter(x, y + offset, s=17, color="white", edgecolor=color, lw=.8, zorder=3)
    if truncated:
        axis.text(x, y + 1, "…", ha="center", va="center", rotation=90, fontsize=10, color=color, zorder=3)


def draw_flow_arrow(axis, start, end, y, label, label_y, color=INK):
    axis.annotate("", (end - 4, y), (start + 4, y),
                  arrowprops={"arrowstyle": "-|>", "lw": 1.15, "color": color, "shrinkA": 0, "shrinkB": 0},
                  zorder=2)
    axis.text((start + end) / 2, label_y, label, ha="center", va="top", fontsize=8, color=color)


def draw_mlp(axis):
    axis.text(8, 177, "MLP", fontsize=10.5, weight="bold", color=GOLD)
    columns = (
        (96, "Camada de entrada", "3.072 valores RGB", (-27, 0, 27), TEAL),
        (267, "Camada oculta 1", "128 neurônios", (-36, -12, 12, 36), INK),
        (439, "Camada oculta 2", "64 neurônios", (-29, 0, 29), INK),
        (611, "Camada de saída", "10 escores", (-25, 0, 25), GOLD),
    )
    layers = []
    for x, label, shape, offsets, color in columns:
        axis.text(x, 155, label, ha="center", fontsize=8)
        axis.text(x, 139, shape, ha="center", fontsize=8.5, weight="bold")
        units = [Circle((x, 85 + offset), radius=9, facecolor="white", edgecolor=color,
                        linewidth=1.5, zorder=3) for offset in offsets]
        for unit in units:
            axis.add_patch(unit)
        layers.append(units)

    arrow = {"arrowstyle": "-|>", "color": "#52687D", "lw": .66, "mutation_scale": 7,
             "shrinkA": .8, "shrinkB": .8, "zorder": 2}
    for source, target, label in zip(layers[:-1], layers[1:], ("Densa + ReLU", "Densa + ReLU", "Linear"), strict=True):
        for start in source:
            for end in target:
                axis.add_patch(FancyArrowPatch(start.center, end.center, patchA=start, patchB=end, **arrow))
        label_x = (source[0].center[0] + target[0].center[0]) / 2
        axis.text(label_x, 29, label, ha="center", fontsize=8)
    for unit in layers[0]:
        axis.add_patch(FancyArrowPatch((31, unit.center[1]), unit.center, patchB=unit, **arrow))
    for unit in layers[-1]:
        axis.add_patch(FancyArrowPatch(unit.center, (676, unit.center[1]), patchA=unit, **arrow))


def architecture_flows():
    figure, axis = plt.subplots(figsize=(7.1, 3.75))
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    axis.set(xlim=(0, 710), ylim=(0, 375), aspect="equal")
    axis.axis("off")

    rgb = ("#DFEBFA", "#DCEDE4", "#F7E0DE")
    maps = ("#E6F3F5", "#CCE8EC")
    representative = np.array([-31, -22, -13, 13, 22, 31])
    outputs = np.linspace(-31, 31, 10)

    cnn_y = 274
    axis.text(8, 364, "CNN de referência", fontsize=10.5, weight="bold", color=TEAL)
    stacks = (
        (42, 60, rgb, "Entrada RGB", "3 × 32 × 32"),
        (151, 60, maps * 3, "Mapas", "32 × 32 × 32"),
        (255, 30, maps * 3, "Mapas", "32 × 16 × 16"),
        (350, 30, maps * 4, "Mapas", "64 × 16 × 16"),
        (441, 15, maps * 4, "Mapas", "64 × 8 × 8"),
    )
    spans = []
    for x, size, colors, label, shape in stacks:
        spans.append(draw_map_stack(axis, x, cnn_y, size, colors))
        axis.text(x, 341, label, ha="center", fontsize=8)
        axis.text(x, 325, shape, ha="center", fontsize=8.5, weight="bold")
    for x, label, shape, offsets, vector in (
        (549, "Vetor", "4.096 valores", representative, True),
        (666, "Saída", "10 escores", outputs, False),
    ):
        draw_unit_column(axis, x, cnn_y, offsets, TEAL, vector=vector, truncated=vector)
        spans.append((x - 5, x + 5))
        axis.text(x, 341, label, ha="center", fontsize=8)
        axis.text(x, 325, shape, ha="center", fontsize=8.5, weight="bold")
    convolution = ("Convolução\n3 × 3 + ReLU", TEAL)
    pooling = ("Max pooling\n2 × 2", GOLD)
    operations = (convolution, pooling, convolution, pooling, ("Flatten", INK), ("Linear", INK))
    for (_, right), (left, _), (label, color) in zip(spans[:-1], spans[1:], operations, strict=True):
        draw_flow_arrow(axis, right, left, cnn_y, label, 217, color)

    draw_mlp(axis)
    save(figure, "fluxo_arquiteturas", ASSETS)


def draw_finalist_cnn(axis, y, title, color, *, residual):
    axis.text(8, y + 79, title, fontsize=10.5, weight="bold", color=color)
    rgb = ("#DFEBFA", "#DCEDE4", "#F7E0DE")
    _, previous = draw_map_stack(axis, 42, y, 42, rgb)
    axis.text(42, y + 32, "3 × 32 × 32", ha="center", fontsize=8.5, weight="bold")
    arrow = {"arrowstyle": "-|>", "mutation_scale": 7, "lw": 1,
             "shrinkA": .2, "shrinkB": .6, "zorder": 2}
    segments = []
    for number, (left, channels, spatial_size) in enumerate(((87, 32, 16), (330, 64, 8)), start=1):
        height = 73 if residual else 48
        axis.add_patch(Rectangle((left, y - 24), 222, height, facecolor="white",
                                 edgecolor="#BFCBD3", lw=.75, zorder=0))
        axis.text(left + 111, y + 58, f"Estágio {number} · {channels} canais",
                  ha="center", fontsize=8.5, weight="bold")
        axis.text(left + 111, y - 37, f"Após o pool · {channels} × {spatial_size} × {spatial_size}",
                  ha="center", fontsize=8)
        convolutions = "Conv. 3 × 3 + ReLU\nConv. 3 × 3" if residual else "2 × (Conv. 3 × 3\n+ ReLU)"
        pool = "ReLU\nMax pool\n2 × 2" if residual else "Max pool\n2 × 2"
        for position, width, label in ((24, 100, convolutions), (155, 61, pool)):
            axis.add_patch(Rectangle((left + position, y - 18), width, 36, facecolor="#F2F6F8",
                                     edgecolor=color, lw=.8, zorder=3))
            axis.text(left + position + width / 2, y, label, ha="center", va="center", fontsize=7)
        segments.append((previous, left + 24))
        if residual:
            split, merge = left + 11, left + 140
            axis.plot((split, split, merge), (y, y + 31, y + 31), color=GOLD, lw=1, zorder=1)
            axis.add_patch(FancyArrowPatch((merge, y + 31), (merge, y + 8), color=GOLD, **arrow))
            axis.scatter(split, y, s=7, color=INK, zorder=3)
            axis.add_patch(Circle((merge, y), radius=7.5, facecolor="white",
                                  edgecolor=color, lw=.8, zorder=3))
            axis.text(merge, y, "+", ha="center", va="center", fontsize=9, zorder=4)
            axis.text((split + merge) / 2, y + 37, "Atalho 1 × 1", ha="center", fontsize=7.5, color=GOLD)
            segments.extend(((left + 124, merge - 7.5), (merge + 7.5, left + 155)))
        else:
            segments.append((left + 124, left + 155))
        previous = left + 216
    for start, end in segments:
        axis.add_patch(FancyArrowPatch((start, y), (end, y), color=color, **arrow))

    vector, output = 597, 681
    draw_unit_column(axis, vector, y, (-22, -14, 14, 22), color, vector=True, truncated=True)
    draw_unit_column(axis, output, y, np.linspace(-24, 24, 10), color)
    axis.text(vector, y + 32, "4.096 valores", ha="center", fontsize=7.8, weight="bold")
    axis.text(output, y + 32, "10 escores", ha="center", fontsize=7.8, weight="bold")
    draw_flow_arrow(axis, previous, vector - 5, y, "Flatten", y - 30)
    draw_flow_arrow(axis, vector + 5, output - 5, y, "Linear", y - 30)


def finalist_flows():
    figure, axis = plt.subplots(figsize=(7.1, 4.7))
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    axis.set(xlim=(0, 710), ylim=(0, 470), aspect="equal")
    axis.axis("off")
    draw_finalist_cnn(axis, 379, "CNN residual", TEAL, residual=True)
    draw_finalist_cnn(axis, 236, "CNN mais profunda", GOLD, residual=False)
    draw_mlp(axis)
    save(figure, "fluxo_finalistas", ASSETS)


def validation_tables(manifest, ranking, selected):
    sizes = (
        ("Treino", "train"), ("Validação", "validation"), ("Teste oficial", "test"),
    )
    table_rows("particoes.tex", [
        (name, count(len(manifest["splits"][key]) // len(CLASSES)), count(len(manifest["splits"][key])))
        for name, key in sizes
    ], ASSETS)
    seeds = manifest["config"]["search"]["seeds"]
    costs, budgets = architecture_costs(
        manifest, ranking, config_path=ROOT / "configs" / "cifar10.json", results=RESULTS, seeds=seeds,
    )
    names = [row["model"] for row in selected]
    model_training_time(names, [median(budgets[name]) for name in names], ASSETS)
    reference = next(
        row for row in ranking
        if row["model"] == "referencia" and row["learning_rate"] == "0.001" and row["weight_decay"] == "0.0001"
    )
    fixed_reference = float(reference["validation_accuracy_mean"])
    topologies = []
    common_accuracy = {}
    for name, display in MODELS.items():
        rows = [row for row in ranking if row["model"] == name]
        common = next(
            row for row in rows if row["learning_rate"] == "0.001" and row["weight_decay"] == "0.0001"
        )
        best = rows[0]
        accuracy = float(common["validation_accuracy_mean"])
        common_accuracy[name] = accuracy
        topologies.append((
            display, percent(accuracy), percent(accuracy - fixed_reference),
            percent(best["validation_accuracy_mean"]), count(best["parameters"]),
            decimal(costs[name][1] / 1_000_000),
            decimal(median(budgets[name]), 1),
        ))
    table_rows("arquiteturas.tex", topologies, ASSETS)
    findings = {
        "EfeitoProfundidade": percent(common_accuracy["profunda"] - fixed_reference),
        "EfeitoLargura": percent(common_accuracy["larga"] - fixed_reference),
        "EfeitoAtalho": percent(common_accuracy["residual"] - common_accuracy["profunda"]),
        "MacReferencia": decimal(costs["referencia"][1] / 1_000_000),
        "MacSeparavel": decimal(costs["separavel"][1] / 1_000_000),
    }
    (ASSETS / "arquiteturas_valores.tex").write_text(
        "\n".join(rf"\newcommand{{\{key}}}{{{value}}}" for key, value in findings.items()) + "\n",
        encoding="utf-8",
    )

    all_seeds = (*seeds, manifest["config"]["search"]["final_seed"])
    epoch_rows = []
    for row in selected:
        histories = [
            read_csv(run_folder(row, RESULTS) / f"seed-{seed}" / "history.csv") for seed in all_seeds
        ]
        best_25 = mean(max(float(epoch["validation_accuracy"]) for epoch in history[:25]) for history in histories)
        best_all = mean(max(float(epoch["validation_accuracy"]) for epoch in history) for history in histories)
        gaps = []
        for history, seed in zip(histories, all_seeds, strict=True):
            record = json.loads((run_folder(row, RESULTS) / f"seed-{seed}" / "metrics.json").read_text())
            gaps.append(record["clean_train_last_accuracy"] - float(history[-1]["validation_accuracy"]))
        epoch_rows.append((MODELS[row["model"]], percent(best_25), percent(best_all),
                           percent(best_all - best_25), percent(mean(gaps))))
    table_rows("epocas.tex", epoch_rows, ASSETS)


def signed(value):
    rounded = round(value, 2)
    return f"{rounded:+.2f}".replace(".", ",") if rounded else "0,00"


def controlled_comparisons(ranking, seeds):
    contrasts = read_csv(ABLATIONS / "contrastes.csv")
    by_seed = {(row["base"], row["variant"], int(row["seed"])): row for row in contrasts}
    common_rows = []
    for before, after, change in CONTRASTS[:6]:
        runs = [by_seed[before, after, seed] for seed in seeds]
        delta = [float(run["delta_pp"]) for run in runs]
        common_rows.append((
            rf"{MODEL_NAMES[before]} $\to$ {MODEL_NAMES[after]}", change,
            percent(mean(float(run["validation_before"]) for run in runs)),
            percent(mean(float(run["validation_after"]) for run in runs)),
            *[signed(value) for value in delta], signed(mean(delta)),
        ))
    table_rows("contrastes_fixos.tex", common_rows, ASSETS)

    values = {
        (row["model"], float(row["learning_rate"]), float(row["weight_decay"])):
            100 * float(row["validation_accuracy_mean"])
        for row in ranking
    }
    recipes = sorted({(lr, decay) for _, lr, decay in values})
    figure, axis = plt.subplots(figsize=(7, 2.85), layout="constrained")
    for index, (before, after, _) in enumerate(CONTRASTS[:6]):
        deltas = [values[after, *recipe] - values[before, *recipe] for recipe in recipes]
        y = len(common_rows) - index - 1
        axis.plot([min(deltas), max(deltas)], [y, y], color="#A7B3BD", linewidth=1.5)
        axis.scatter(deltas, [y] * len(deltas), color=INK, alpha=.5, s=16, zorder=2,
                     label="Quatro ajustes da grade" if index == 0 else None)
        fixed = values[after, FIXED.learning_rate, FIXED.weight_decay] - values[before, FIXED.learning_rate, FIXED.weight_decay]
        axis.scatter(fixed, y, color=TEAL, marker="D", s=35, zorder=3,
                     label="Ajuste fixo" if index == 0 else None)
    axis.set(yticks=range(len(common_rows)),
             yticklabels=[MODEL_NAMES[after] for _, after, _ in CONTRASTS[:6]][::-1],
             xlabel="Diferença de acurácia frente à base pareada (p.p.)")
    axis.axvline(0, color="#8294A3", lw=.8)
    axis.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2, frameon=False)
    axis.grid(axis="x", color="#E3E8EC")
    save(figure, "contrastes_fixos", ASSETS)
    optimizer_contrasts(values)


def optimizer_contrasts(values):
    lrs = sorted({lr for _, lr, _ in values})
    decays = sorted({decay for _, _, decay in values})
    rows = []
    lr_effects, decay_effects = [], []
    for model in MODELS:
        lr_delta = [values[model, lrs[1], decay] - values[model, lrs[0], decay] for decay in decays]
        decay_delta = [values[model, lr, decays[1]] - values[model, lr, decays[0]] for lr in lrs]
        lr_effects.append(lr_delta)
        decay_effects.append(decay_delta)
        rows.append((MODELS[model], *[signed(value) for value in (*lr_delta, *decay_delta)]))
    table_rows("hiperparametros_pares.tex", rows, ASSETS)

    figure, axes = plt.subplots(1, 2, figsize=(7.1, 3.1), layout="constrained", sharey=True)
    positions = np.arange(len(MODELS))
    for axis, effects, title, labels in (
        (axes[0], lr_effects, "Aumentar a taxa de aprendizado", ("WD 0,0001", "WD 0,01")),
        (axes[1], decay_effects, "Aumentar o weight decay", ("Taxa 0,0003", "Taxa 0,001")),
    ):
        first, second = np.asarray(effects).T
        axis.axvline(0, color="#8294A3", lw=.8)
        axis.scatter(first, positions - .10, color=TEAL, marker="o", label=labels[0], s=22, zorder=2)
        axis.scatter(second, positions + .10, color=GOLD, marker="D", label=labels[1], s=22, zorder=2)
        axis.set(title=title, xlabel="Diferença (p.p.)")
        axis.legend(loc="lower center", bbox_to_anchor=(.5, -.29), frameon=False, fontsize=7.3, ncol=2)
        axis.grid(axis="x", color="#E3E8EC")
    axes[0].set(yticks=positions, yticklabels=MODELS.values(), ylim=(len(MODELS) - .5, -.5))
    save(figure, "hiperparametros_pares", ASSETS)


def architecture_interactions(seeds):
    rows = read_csv(ABLATIONS / "por_semente.csv")
    acc = {(row["model"], int(row["seed"])): 100 * float(row["validation_accuracy"]) for row in rows}
    designs = (
        (
            "Largura × profundidade", ("Uma convolução", "Duas convoluções"), ("32 e 64 canais", "64 e 128 canais"),
            (("referencia", "profunda"), ("larga", "larga_profunda")), "Aumentar a profundidade",
        ),
        (
            "Atalho × entrada do classificador", ("Flatten", "Média global"), ("Sem atalho", "Com atalho"),
            (("profunda", "profunda_media"), ("residual", "residual_media")), "Trocar para média global",
        ),
    )
    figure, axes = plt.subplots(1, 2, figsize=(7.1, 2.95), layout="constrained")
    effects = []
    for axis, (title, columns, labels, models, change) in zip(axes, designs, strict=True):
        y_values = []
        result = []
        for label, (before, after), color, marker in zip(labels, models, (TEAL, GOLD), ("o", "D"), strict=True):
            before_values = np.array([acc[before, seed] for seed in seeds])
            after_values = np.array([acc[after, seed] for seed in seeds])
            endpoints = [before_values.mean(), after_values.mean()]
            y_values.extend(endpoints)
            axis.plot([0, 1], endpoints, marker=marker, color=color, ms=5, label=label)
            axis.annotate(decimal(endpoints[0]), (0, endpoints[0]), xytext=(-7, 2), textcoords="offset points",
                          ha="right", color=color, fontsize=7.5)
            axis.annotate(decimal(endpoints[1]), (1, endpoints[1]), xytext=(7, 2), textcoords="offset points",
                          ha="left", color=color, fontsize=7.5)
            result.append(after_values - before_values)
        axis.set(title=title, xticks=[0, 1], xticklabels=columns, xlim=(-.39, 1.39),
                 ylim=(min(y_values) - 3, max(y_values) + 3), ylabel="Acurácia de validação (%)")
        axis.legend(loc="lower center", bbox_to_anchor=(.5, -.25), frameon=False, ncol=2, fontsize=7.3)
        axis.grid(axis="y", color="#E3E8EC")
        interaction = result[1] - result[0]
        effects.append((change, signed(result[0].mean()), signed(result[1].mean()),
                        *[signed(value) for value in interaction], signed(interaction.mean())))
    save(figure, "interacoes", ASSETS)
    table_rows("interacoes.tex", effects, ASSETS)


def test_tables(selected, manifest):
    metrics = {row["model"]: row for row in read_csv(TEST / "metrics.csv")}
    macro = read_csv(TEST / "macro.csv")
    scores = read_csv(TEST / "scores_by_class.csv")
    per_seed = {(row["model"], int(row["seed"])): row["accuracy"] for row in read_csv(TEST / "per_seed.csv")}
    names = [row["model"] for row in selected]
    values = []
    for name in names:
        row = metrics[name]
        f1 = [float(score["f1"]) for score in macro if score["model"] == name]
        values.append((
            MODELS[name], *(percent(per_seed[name, seed]) for seed in (42, 43, 44)),
            percent(row["test_accuracy_mean"]), percent(row["test_accuracy_std"]),
            rf"{percent(mean(f1))} $\pm$ {percent(stdev(f1))}", count(row["parameters"]),
        ))
    table_rows("teste.tex", values, ASSETS)
    model_overview(metrics, names, ASSETS)

    a, b = names[:2]
    pairs = read_csv(TEST / "paired.csv")
    table_rows("pareado.tex", [
        (row["seed"], count(row["both_correct"]), count(row["only_a_correct"]),
         count(row["only_b_correct"]), count(row["both_wrong"]), decimal(row["accuracy_a_minus_b_pp"]))
        for row in pairs
    ], ASSETS)
    values = {"NomePrimeiraCNN": MODELS[a], "NomeSegundaCNN": MODELS[b],
              "MelhorValidacaoA": percent(selected[0]["validation_accuracy_mean"]),
              "MelhorValidacaoB": percent(selected[1]["validation_accuracy_mean"]),
              "MelhorValidacaoMLP": percent(selected[2]["validation_accuracy_mean"])}
    values.update(class_metrics(scores, names, CLASSES, ASSETS))
    best = max((a, b), key=lambda model: float(metrics[model]["test_accuracy_mean"]))
    values["NomeMelhorNoTeste"] = MODELS[best]
    values["AcuraciaMelhor"] = percent(metrics[best]["test_accuracy_mean"])
    values["AcuraciaMLP"] = percent(metrics["mlp"]["test_accuracy_mean"])
    values["DiferencaComMLP"] = percent(
        float(metrics[best]["test_accuracy_mean"]) - float(metrics["mlp"]["test_accuracy_mean"])
    )
    values["VantagemParametros"] = percent(1 - int(metrics[best]["parameters"]) / int(metrics["mlp"]["parameters"]))
    values["DiferencaPareadaMedia"] = decimal(mean(float(row["accuracy_a_minus_b_pp"]) for row in pairs))
    _, actual, predictions = test_predictions(manifest, test=TEST, finalists=tuple(names))
    focus_pairs = [(CLASSES.index(left), CLASSES.index(right)) for left, right in PAIRS]
    values.update(error_charts(actual, predictions, names, focus_pairs, ASSETS))
    individual = (predictions == actual).mean(axis=1)
    lower, upper = paired_bootstrap(actual, (individual[:1] - individual[1:2]))[0]
    values["PareadoInferior"] = decimal(lower)
    values["PareadoSuperior"] = decimal(upper)
    (ASSETS / "valores.tex").write_text(
        "\n".join(rf"\newcommand{{\{key}}}{{{value}}}" for key, value in values.items()) + "\n",
        encoding="utf-8",
    )
    copyfile(TEST / "confusions.png", ASSETS / "matrizes.png")


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((RESULTS / "experiment.json").read_text())
    selection = json.loads((RESULTS / "selection.json").read_text())
    selected = [*selection["cnns"], selection["mlp"]]
    ranking = read_csv(RESULTS / "ranking.csv")
    val = [100 * float(row["validation_accuracy_mean"]) for row in ranking]
    lower, upper = (int(min(val) // 10 * 10), int(max(val) // 10 * 10 + 10))
    sample_gallery(manifest)
    architecture_flows()
    finalist_flows()
    search_figure(ranking, selection, assets=ASSETS, bounds=(lower, upper))
    validation_tables(manifest, ranking, selected)
    if (ABLATIONS / "contrastes.csv").is_file():
        controlled_comparisons(ranking, manifest["config"]["search"]["seeds"])
        architecture_interactions(manifest["config"]["search"]["seeds"])
    learning_curves(selected, results=RESULTS, assets=ASSETS)
    test_tables(selected, manifest)
    generate_mlp_analysis(manifest, selected, TEST, ASSETS, IMAGES)


if __name__ == "__main__":
    main()
