# Projeto 5 — CNNs e MLP para classificação de imagens

## CIFAR-10

O experimento usa as dez classes oficiais em RGB a 32×32. A validação retira
500 imagens por classe do treino oficial. As 10.000 imagens de teste são
avaliadas depois da seleção de duas topologias distintas de CNN e da MLP.
As matrizes permitem examinar, entre outros pares, gato e cachorro, cervo
e cavalo, e automóvel e caminhão.

```bash
uv sync --locked
uv run projeto5 prepare --dataset cifar10 --download
uv run projeto5 pilot --config configs/cifar10.json --output results/cifar10-pilot
uv run projeto5 sweep --config configs/cifar10.json --output results/cifar10
uv run projeto5 evaluate --config configs/cifar10.json --output results/cifar10
uv run python -m projeto5.ablacoes_cifar10
```

O [JSON do CIFAR-10](configs/cifar10.json) registra as sete CNNs, a MLP,
a grade de busca e a regularização. A avaliação salva o F1 macro, as
métricas por classe e semente e os escores dos checkpoints em
`results/cifar10/test/`. O relatório compara acurácia, parâmetros, F1 por classe
e as previsões das duas CNNs e da MLP nas mesmas fotos.
[Relatório em PDF](relatorio/cifar10/relatorio.pdf) · [Fonte LaTeX](relatorio/cifar10/main.tex)

As ablações reutilizam as execuções do ajuste fixo e acrescentam seis treinos
para cruzar largura com profundidade e atalho residual com média global. A
análise usa a validação e registra cada contraste por semente em
`results/cifar10-ablacoes/contrastes.csv`. Para atualizar as figuras e tabelas,
execute `uv run python relatorio/gerar_cifar10.py`.

### Versão simples

```bash
uv run python simples.py
```

O [script](simples.py) prepara o CIFAR-10, treina a CNN profunda e a MLP por
cinco épocas e imprime a acurácia no teste oficial e o número de parâmetros.
Ele usa CUDA quando disponível e CPU nos demais casos.

## Food-101

Classificação de dez pratos do Food-101 em cinco pares. Espaguete à bolonhesa e
à carbonara, pho e ramen, hambúrguer e sanduíche de porco desfiado, panqueca e
waffle, bolo de chocolate e red velvet. [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/)

## Executar na RTX

Execute na raiz do projeto, com Linux, `uv` e o driver NVIDIA em funcionamento.

```bash
uv sync --locked
uv run projeto5 prepare --download
uv run projeto5 pilot
uv run projeto5 sweep
uv run projeto5 evaluate
```

`prepare --download` mostra o progresso do download de cerca de 5 GB, verifica
o checksum e extrai as dez classes. Essa etapa usa apenas a biblioteca padrão
do Python. Se já tiver o arquivo, use
`uv run projeto5 prepare --archive /caminho/food-101.tar.gz`. Se o Food-101
já estiver extraído, indique `--data /caminho/food-101` ao executar os outros
comandos. A pasta deve conter `images/` e os metadados oficiais em `meta/`.

O dispositivo padrão é `cuda`, com precisão mista FP16. Use `--device cuda:1`
para outra GPU, `--device cpu` para verificações em CPU e `--no-amp` para
CUDA com precisão completa. Quando há espaço na GPU, o experimento carrega
as imagens pré-processadas uma vez por partição e as reutiliza nos treinos.
O piloto testa as oito redes e grava
`results/pilot/pilot.csv` com imagens por segundo e pico de memória alocada pela
GPU. Se o lote inicial de 128 exceder a VRAM, tente, por exemplo,
`uv run projeto5 pilot --batch-size 64 --output results/pilot-64`. Depois,
registre o lote escolhido no JSON da busca.

## Variar uma topologia ou um hiperparâmetro

```bash
uv run projeto5 train --model media_global --lr 0.001 --weight-decay 0.0001 --seed 42
uv run projeto5 sweep --config configs/food101.json --output results/food101
uv run projeto5 evaluate --config configs/food101.json --output results/food101
```

O [JSON do experimento](configs/food101.json) define resolução, lote, épocas,
paralelismo da leitura, sementes, grade de hiperparâmetros e modelos. Para
acrescentar uma CNN, adicione um objeto a `models` com um `name` único. A
tabela descreve os campos da arquitetura.

| Campo | O que controla |
| --- | --- |
| `channels` | Largura de cada estágio. Cada estágio termina com *max pooling* 2×2. |
| `convs_per_stage` | Número de convoluções por estágio. |
| `kernel_size` | Lado ímpar do filtro. A convolução conserva as dimensões espaciais. |
| `head` | `flatten` achata os mapas. `average` calcula a média espacial de cada mapa. |
| `block` | `standard`, `residual` (ao menos duas convoluções por estágio) ou `separable`. |
| `kind` e `hidden` | Use `kind: "mlp"` para a MLP e `hidden` para as larguras das camadas densas. |

Para retomar a busca, repita o mesmo `sweep` com o mesmo `--output`. O script
reutiliza os treinos concluídos e reinicia cada treino interrompido a
partir da semente original. Para comparar outro conjunto de configurações,
use um novo diretório de saída.

## Protocolo e resultados

- **Partições.** Há 6.750 imagens para treino e 750 para validação. A validação
  retira 75 imagens por classe do treino oficial, com semente fixa. As 2.500
  imagens do teste oficial são usadas após a seleção. Todas as redes recebem o
  mesmo recorte central RGB redimensionado para 96×96 e normalizado com a
  média e o desvio-padrão do treino.
- **Busca.** São sete CNNs, quatro combinações de taxa de aprendizado e *weight
  decay* e duas sementes, totalizando 56 treinos de CNN. A MLP achatada com
  camadas de 128 e 64 neurônios usa a mesma grade e soma mais 8 treinos. Todos
  usam AdamW, entropia cruzada e 25 épocas. Cada treino preserva o checkpoint
  de maior acurácia de validação, com preferência pela primeira época em
  empate.
- **Seleção e teste.** `ranking.csv` ordena as configurações pela acurácia média
  de validação, com desempate pelo menor número de parâmetros treináveis.
  `selection.json` registra as duas melhores topologias distintas de CNN e a
  melhor configuração da MLP. Para cada uma das três, `evaluate` acrescenta
  uma terceira semente e avalia os checkpoints das três sementes no mesmo teste.
- **Artefatos.** `runs/` guarda checkpoints, curvas por época em CSV e métricas.
  `test/metrics.csv` compara acurácia de teste (fração de 0 a 1, média e desvio
  amostral) e parâmetros das três redes. `test/confusions.png` mostra as duas
  matrizes normalizadas por classe verdadeira e com a mesma escala. Os CSVs
  correspondentes somam as contagens das três sementes. `test/paired.csv`
  mede, por semente, os acertos exclusivos e a diferença em pontos percentuais.
  `test/per_class.csv` detalha as diferenças por classe e `test/predictions.csv`
  registra as previsões por foto. Quando há acertos exclusivos na primeira
  semente, `test/disagreements.png` reúne exemplos.

`uv run pytest` verifica as topologias e percorre o experimento em CPU com um
conjunto sintético. Esse teste dispensa o download do Food-101.

## Estudo de sobreajuste

`uv run python -m projeto5.estudo_sobreajuste` compara a receita original
com aumento de dados e com aumento de dados, dropout e redução da taxa de
aprendizado por cosseno. São oito treinos de 60 épocas com as sementes 42 e
43. Os resultados de validação ficam em `results/sobreajuste/` e são usados
para gerar a seção complementar do relatório.
