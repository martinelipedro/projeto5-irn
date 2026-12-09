import argparse
import tarfile
from dataclasses import replace
from pathlib import Path

from .config import load_config
from .food101 import prepare
from .storage import locked, write_csv

DEFAULT_DATA = Path("data/food-101")
DEFAULT_CONFIG = Path("configs/food101.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="projeto5", description="CNNs e MLP para classificação de imagens.")
    commands = parser.add_subparsers(dest="command", required=True)
    dataset = commands.add_parser("prepare", help="Prepara o conjunto de dados.")
    dataset.add_argument("--dataset", choices=("food101", "cifar10"), default="food101")
    dataset.add_argument("--data", type=Path)
    source = dataset.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, help="Caminho para o arquivo oficial compactado.")
    source.add_argument("--download", action="store_true", help="Baixa o arquivo oficial.")

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    shared.add_argument("--data", type=Path)
    shared.add_argument("--device", default="cuda", help="Dispositivo PyTorch, como cuda, cuda:1 ou cpu.")
    shared.add_argument("--no-amp", action="store_true", help="Usa precisão completa no CUDA.")
    shared.add_argument("--batch-size", type=int, help="Sobrescreve o tamanho do lote do JSON.")

    pilot = commands.add_parser("pilot", parents=[shared], help="Mede memória e tempo por topologia.")
    pilot.add_argument("--batches", type=int, default=8)
    pilot.add_argument("--output", type=Path, default=Path("results/pilot"))

    single = commands.add_parser("train", parents=[shared], help="Treina uma configuração.")
    single.add_argument("--model", required=True)
    single.add_argument("--lr", type=float, required=True)
    single.add_argument("--weight-decay", type=float, required=True)
    single.add_argument("--seed", type=int, default=42)
    single.add_argument("--output", type=Path, default=Path("results/single"))

    batch = commands.add_parser("sweep", parents=[shared], help="Executa ou retoma a busca pela validação.")
    batch.add_argument("--output", type=Path, default=Path("results/food101"))
    final = commands.add_parser("evaluate", parents=[shared], help="Compara as finalistas e a MLP no teste oficial.")
    final.add_argument("--output", type=Path, default=Path("results/food101"))
    return parser


def execute(args: argparse.Namespace) -> None:
    if args.command == "prepare":
        if args.dataset == "cifar10":
            from .cifar10 import prepare as prepare_cifar10

            location = args.data or Path("data/cifar10")
            prepare_cifar10(location, args.archive, args.download)
        else:
            location = args.data or DEFAULT_DATA
            prepare(location, args.archive, args.download)
        print(f"Dados de {args.dataset} disponíveis em {location}.")
        return

    config = load_config(args.config)
    if args.batch_size is not None:
        config = replace(config, training=replace(config.training, batch_size=args.batch_size))
    if args.command == "pilot" and args.batches < 1:
        raise ValueError("--batches deve ser positivo.")

    print(f"Carregando o PyTorch para {args.device}…", flush=True)
    from . import training
    from .experiment import Experiment, sweep
    from .training import Hyperparameters, Runtime

    runtime = Runtime.create(args.device, amp=not args.no_amp)
    if args.command == "train":
        if not 0 <= args.seed < 2**32:
            raise ValueError("--seed deve ser um inteiro entre 0 e 2³² − 1.")
        spec = config.model(args.model)
        hyperparameters = Hyperparameters(args.lr, args.weight_decay)

    data = args.data or (Path("data/cifar10") if config.dataset == "cifar10" else DEFAULT_DATA)
    with locked(args.output):
        experiment = Experiment.open(data, args.output, config, runtime)
        if args.command == "train":
            metrics = experiment.run(spec, hyperparameters, args.seed)
            print(f"Acurácia de validação {metrics['validation_accuracy']:.2%} na época {metrics['best_epoch']}.")
        elif args.command == "pilot":
            results = []
            dataset = experiment.dataset("train")
            for spec in config.models:
                print(f"Medindo {spec.name} com lote {config.training.batch_size}.", flush=True)
                row = training.pilot(spec, config.training, runtime, dataset, args.batches)
                results.append(row)
                memory = "" if row["gpu_peak_mib"] is None else f", pico de {row['gpu_peak_mib']:.0f} MiB"
                print(f"  {row['images_per_second']:.1f} imagens/s{memory}.")
                write_csv(args.output / "pilot.csv", results)
        elif args.command == "sweep":
            sweep(experiment)
        elif args.command == "evaluate":
            from .evaluation import evaluate

            evaluate(experiment)


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        execute(args)
    except KeyboardInterrupt:
        parser.exit(130, "\nExecução interrompida. Os treinos concluídos permanecem disponíveis.\n")
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, tarfile.TarError) as error:
        parser.exit(1, f"Erro: {error}\n")
