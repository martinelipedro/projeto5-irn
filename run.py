from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from projeto5.cifar10 import official_samples, prepare
from projeto5.data import ImageDataset

DATA = Path(__file__).resolve().parent / "data" / "cifar10"
EPOCAS = 5
LOTE = 128


def modelos():
    cnn = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
        nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
        nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 8 * 8, 10),
    )
    mlp = nn.Sequential(
        nn.Flatten(),
        nn.Linear(3 * 32 * 32, 128), nn.ReLU(),
        nn.Linear(128, 64), nn.ReLU(),
        nn.Linear(64, 10),
    )
    return {"CNN profunda": cnn, "MLP": mlp}


def treinar(modelo, treino, dispositivo):
    otimizador = torch.optim.Adam(modelo.parameters(), lr=0.001)
    perda = nn.CrossEntropyLoss()
    modelo.train()
    for epoca in range(1, EPOCAS + 1):
        print(f"  Época {epoca}/{EPOCAS}", flush=True)
        for imagens, classes in treino:
            imagens, classes = imagens.to(dispositivo), classes.to(dispositivo)
            otimizador.zero_grad()
            perda(modelo(imagens), classes).backward()
            otimizador.step()


@torch.inference_mode()
def acuracia(modelo, teste, dispositivo):
    modelo.eval()
    acertos = 0
    for imagens, classes in teste:
        previsoes = modelo(imagens.to(dispositivo)).argmax(dim=1)
        acertos += (previsoes == classes.to(dispositivo)).sum().item()
    return acertos / len(teste.dataset)


def main():
    torch.manual_seed(42)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prepare(DATA, archive=None, download=True)
    amostras_treino, amostras_teste = official_samples(DATA)
    treino = ImageDataset(DATA, amostras_treino, size=32)
    teste = DataLoader(ImageDataset(DATA, amostras_teste, size=32), batch_size=LOTE)
    for nome, modelo in modelos().items():
        print(f"{nome} em {dispositivo}", flush=True)
        lotes = DataLoader(treino, batch_size=LOTE, shuffle=True,
                           generator=torch.Generator().manual_seed(42))
        modelo.to(dispositivo)
        treinar(modelo, lotes, dispositivo)
        parametros = sum(p.numel() for p in modelo.parameters())
        print(f"  Acurácia de teste: {acuracia(modelo, teste, dispositivo):.2%}")
        print(f"  Parâmetros: {parametros:_}")


if __name__ == "__main__":
    main()
