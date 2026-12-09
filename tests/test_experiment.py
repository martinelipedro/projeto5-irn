import csv
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from projeto5 import training
from projeto5.cifar10 import CLASSES as CIFAR_CLASSES
from projeto5.cli import build_parser, main
from projeto5.config import Regularization, Training, load_config
from projeto5.data import CLASSES, CachedBatches, FoodImages, split_samples
from projeto5.food101 import prepare
from projeto5.models import build_model, trainable_parameters

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "food101.json"


def rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


@pytest.fixture
def cpu_threads():
    original = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(original)


def test_configured_topologies(cpu_threads):
    config = load_config(CONFIG_PATH)
    assert len(config.models) == 8
    assert len(list(config.search.grid())) == 4
    parameters = {}
    example = torch.zeros(2, 3, 96, 96)
    with torch.inference_mode():
        for spec in config.models:
            model = build_model(spec, config.training.image_size, len(CLASSES))
            assert model(example).shape == (2, 10)
            parameters[spec.name] = trainable_parameters(model)
    assert parameters["referencia"] == 388_042
    assert parameters["media_global"] == 20_042
    assert parameters["residual"] > parameters["profunda"] > parameters["referencia"]
    assert parameters["separavel"] < parameters["referencia"]


def test_default_outputs():
    parser = build_parser()
    assert parser.parse_args(["pilot"]).output == Path("results/pilot")
    assert parser.parse_args(["sweep"]).output == Path("results/food101")
    assert parser.parse_args(["evaluate"]).output == Path("results/food101")
    assert parser.parse_args(["train", "--model", "mlp", "--lr", "1e-3", "--weight-decay", "0"]).output == Path(
        "results/single"
    )


def test_cached_batches_preserve_shuffle():
    settings = Training(batch_size=3, workers=0)
    images = torch.arange(10).reshape(10, 1, 1, 1)
    labels = torch.arange(10)
    cached = CachedBatches(images, labels, settings, seed=42)
    streamed = torch.utils.data.DataLoader(
        labels, batch_size=3, shuffle=True, generator=torch.Generator().manual_seed(42)
    )
    for _ in range(3):
        for (batch, cached_labels), expected in zip(cached, streamed, strict=True):
            torch.testing.assert_close(cached_labels, expected)
            torch.testing.assert_close(batch.flatten(), expected)


def test_cifar10_split_keeps_all_classes_and_the_official_test(tmp_path):
    (tmp_path / "meta").mkdir()
    for split, length in (("train", 3), ("test", 2)):
        samples = [
            (f"{split}/{name}/1-{index:04d}.png", label)
            for label, name in enumerate(CIFAR_CLASSES) for index in range(length)
        ]
        (tmp_path / "meta" / f"{split}.json").write_text(json.dumps(samples))
    partitions = split_samples(tmp_path, Training(validation_per_class=1), "cifar10")
    assert len(CIFAR_CLASSES) == 10
    assert [len(partition) for partition in partitions.values()] == [20, 10, 20]
    for partition in partitions.values():
        assert {label for _, label in partition} == set(range(10))
    assert not set(partitions["train"]).intersection(partitions["validation"])
    assert all(name.startswith("test/") for name, _ in partitions["test"])


def make_archive(directory):
    source = directory / "source" / "food-101"
    (source / "meta").mkdir(parents=True)
    (source / "images" / "pizza").mkdir(parents=True)
    Image.new("RGB", (16, 16)).save(source / "images" / "pizza" / "excluded.jpg")
    for split, count in (("train", 3), ("test", 2)):
        metadata = {}
        for index, name in enumerate(CLASSES):
            folder = source / "images" / name
            folder.mkdir(parents=True, exist_ok=True)
            ids = [f"{name}/{split}-{i}" for i in range(count)]
            for i, image_id in enumerate(ids):
                color = (index * 24, i * 70, 255 - index * 20)
                Image.new("RGB", (20, 16), color).save(source / "images" / f"{image_id}.jpg")
            metadata[name] = ids
        (source / "meta" / f"{split}.json").write_text(json.dumps(metadata))
    archive = directory / "food-101.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source, arcname="food-101")
    return archive


def test_sweep_resume_and_evaluate(tmp_path, cpu_threads):
    archive = make_archive(tmp_path)
    data = tmp_path / "data" / "food-101"
    subprocess.run(
        [sys.executable, "-S", "-m", "projeto5", "prepare", "--data", str(data), "--archive", str(archive)],
        env={**os.environ, "PYTHONPATH": str(CONFIG_PATH.parents[1] / "src")},
        check=True,
    )
    assert not (data / "images" / "pizza").exists()
    assert len(list((data / "images").glob("*/*.jpg"))) == 50
    config = json.loads(CONFIG_PATH.read_text())
    config["training"].update(epochs=1, workers=0, image_size=12, batch_size=10, validation_per_class=1)
    config["search"].update(learning_rates=[0.001], weight_decays=[0.0001])
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    output = tmp_path / "results"
    options = ["--config", str(config_path), "--data", str(data), "--device", "cpu", "--output", str(output)]

    # The real files from the official test split are inaccessible during selection.
    withheld = list((data / "images").glob("*/test-*"))
    for image in withheld:
        image.rename(image.with_suffix(".held"))
    main(["pilot", "--batches", "1", *options, "--output", str(tmp_path / "pilot")])
    assert len(rows(tmp_path / "pilot" / "pilot.csv")) == 8
    main(["train", "--model", "referencia", "--lr", "0.001", "--weight-decay", "0.0001", *options])
    assert len(list(output.glob("runs/**/best.pt"))) == 1
    main(["sweep", *options])
    ranking = rows(output / "ranking.csv")
    assert len(ranking) == 8
    assert (ranking[0]["validation_accuracy_mean"], ranking[0]["parameters"]) == (
        max(
            ((row["validation_accuracy_mean"], row["parameters"]) for row in ranking),
            key=lambda pair: (float(pair[0]), -int(pair[1])),
        )
    )
    saved_runs = {path: path.stat().st_mtime_ns for path in output.glob("runs/**/best.pt")}
    assert len(saved_runs) == 16
    main(["sweep", *options])
    assert {path: path.stat().st_mtime_ns for path in saved_runs} == saved_runs
    for image in withheld:
        image.with_suffix(".held").rename(image)

    main(["evaluate", *options])
    assert len(list(output.glob("runs/**/best.pt"))) == 19
    test = output / "test"
    summary = rows(test / "metrics.csv")
    assert [row["kind"] for row in summary] == ["cnn", "cnn", "mlp"]
    assert summary[0]["model"] != summary[1]["model"]
    assert len(rows(test / "predictions.csv")) == 3 * 3 * 20
    with np.load(test / "logits.npz") as scores:
        logits = scores["logits"]
        assert logits.shape == (3, 3, 20, 10)
        assert np.isfinite(logits).all()
        classes = scores["classes"]
        assert classes[logits.argmax(axis=-1)].ravel().tolist() == [
            row["predicted"] for row in rows(test / "predictions.csv")
        ]
    for comparison in rows(test / "paired.csv"):
        a, b = int(comparison["only_a_correct"]), int(comparison["only_b_correct"])
        assert a + b + int(comparison["both_correct"]) + int(comparison["both_wrong"]) == 20
        assert float(comparison["accuracy_a_minus_b_pp"]) == pytest.approx(100 * (a - b) / 20)
    for model in summary[:2]:
        for row in rows(test / f"confusion_{model['model']}.csv"):
            assert sum(int(row[label]) for label in CLASSES) == 3 * 2
    assert (test / "confusions.png").stat().st_size > 0


def test_regularized_train_keeps_evaluation_clean(tmp_path, cpu_threads, monkeypatch):
    source = make_archive(tmp_path)
    data = tmp_path / "data" / "food-101"
    prepare(data, source, False)
    settings = Training(
        image_size=12, batch_size=10, epochs=3, workers=0,
        regularization=Regularization(augmentation=True, dropout=.35, cosine=True),
    )
    spec = load_config(CONFIG_PATH).model("residual")
    runtime = training.Runtime.create("cpu", amp=False)
    def samples(index):
        return [(f"{name}/train-{index}.jpg", label) for label, name in enumerate(CLASSES)]
    train_data = FoodImages(data, samples(0), 12)
    validation_data = FoodImages(data, samples(1), 12)
    calls = []
    original = training.augment_batch

    def track_augmentation(images, generator):
        changed = original(images, generator)
        assert not torch.equal(images, changed)
        calls.append(images.shape)
        return changed

    monkeypatch.setattr(training, "augment_batch", track_augmentation)
    output = tmp_path / "run"
    params = training.Hyperparameters(.001, .0001)
    metrics = training.train(spec, params, 42, settings, runtime, train_data, validation_data, output)
    history = rows(output / "history.csv")
    assert [float(row["learning_rate"]) for row in history] == pytest.approx([.001, .000525, .00005])
    assert len(calls) == settings.epochs
    assert 0 <= metrics["clean_train_last_accuracy"] <= 1
    assert len(training.predict(spec, output / "best.pt", settings, runtime, validation_data)) == 10
    assert len(calls) == settings.epochs
