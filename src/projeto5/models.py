from torch import nn

from .config import ModelSpec


class ResidualStage(nn.Module):
    def __init__(self, blocks: list[nn.Module], in_channels: int, out_channels: int):
        super().__init__()
        self.convs = nn.Sequential(*blocks)
        self.shortcut = (
            nn.Identity() if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )
        self.activation = nn.ReLU()

    def forward(self, features):
        return self.activation(self.convs(features) + self.shortcut(features))


def build_model(spec: ModelSpec, image_size: int, classes: int, *, dropout: float = 0.0) -> nn.Module:
    if spec.kind == "mlp":
        layers: list[nn.Module] = [nn.Flatten()]
        widths = (3 * image_size**2, *spec.hidden)
        for inputs, outputs in zip(widths, widths[1:]):
            layers.extend((nn.Linear(inputs, outputs), nn.ReLU()))
            if dropout:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(widths[-1], classes))
        return nn.Sequential(*layers)

    layers = []
    inputs = 3
    for outputs in spec.channels:
        convolutions = []
        for index in range(spec.convs_per_stage):
            in_channels = inputs if index == 0 else outputs
            if spec.block == "separable":
                convolutions.extend((
                    nn.Conv2d(in_channels, in_channels, spec.kernel_size,
                              padding=spec.kernel_size // 2, groups=in_channels, bias=False),
                    nn.Conv2d(in_channels, outputs, kernel_size=1),
                ))
            else:
                convolutions.append(
                    nn.Conv2d(in_channels, outputs, spec.kernel_size, padding=spec.kernel_size // 2)
                )
            if spec.block != "residual" or index < spec.convs_per_stage - 1:
                convolutions.append(nn.ReLU())
        if spec.block == "residual":
            layers.append(ResidualStage(convolutions, inputs, outputs))
        else:
            layers.extend(convolutions)
        layers.append(nn.MaxPool2d(2))
        inputs = outputs

    if spec.head == "average":
        layers.append(nn.AdaptiveAvgPool2d(1))
        features = inputs
    else:
        features = inputs * (image_size // 2 ** len(spec.channels)) ** 2
    layers.append(nn.Flatten())
    if dropout:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(features, classes))
    return nn.Sequential(*layers)


def trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
