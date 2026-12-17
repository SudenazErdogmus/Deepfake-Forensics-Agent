import torch
import torch.nn as nn
from torchvision.models import (
    efficientnet_b0,
    EfficientNet_B0_Weights,
)


class RGBNormalization(nn.Module):
    def __init__(self):
        super().__init__()

        self.register_buffer(
            "mean",
            torch.tensor(
                [0.485, 0.456, 0.406]
            ).view(1, 3, 1, 1),
        )

        self.register_buffer(
            "std",
            torch.tensor(
                [0.229, 0.224, 0.225]
            ).view(1, 3, 1, 1),
        )

    def forward(self, x):
        return (x - self.mean) / self.std


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.normalize = RGBNormalization()

        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 192),
            nn.AdaptiveAvgPool2d((2, 2)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(192 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        x = self.normalize(x)
        x = self.features(x)
        return self.classifier(x)


class FrequencyBranch(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            conv_block(1, 16),
            conv_block(16, 32),
            conv_block(32, 64),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(64 * 16, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

    def forward(self, x):
        with torch.autocast(
            device_type=x.device.type,
            enabled=False
        ):
            x = x.float()

            gray = (
                0.299 * x[:, 0:1]
                + 0.587 * x[:, 1:2]
                + 0.114 * x[:, 2:3]
            )

            gray = gray - gray.mean(
                dim=(-2, -1),
                keepdim=True,
            )

            spectrum = torch.fft.fft2(
                gray,
                norm="ortho",
            )

            spectrum = torch.fft.fftshift(
                spectrum,
                dim=(-2, -1),
            )

            magnitude = torch.log1p(
                spectrum.abs()
            )

            mean = magnitude.mean(
                dim=(-2, -1),
                keepdim=True,
            )

            std = magnitude.std(
                dim=(-2, -1),
                keepdim=True,
                unbiased=False,
            ).clamp_min(1e-6)

            magnitude = (
                magnitude - mean
            ) / std

        return self.features(magnitude)


class EfficientNetDetector(nn.Module):
    def __init__(
        self,
        pretrained=True,
        hybrid=False,
    ):
        super().__init__()

        self.hybrid = hybrid
        self.normalize = RGBNormalization()

        weights = (
            EfficientNet_B0_Weights.DEFAULT
            if pretrained
            else None
        )

        self.backbone = efficientnet_b0(
            weights=weights
        )

        feature_size = (
            self.backbone.classifier[1].in_features
        )

        self.backbone.classifier = nn.Identity()

        if hybrid:
            self.frequency_branch = FrequencyBranch()
            feature_size += 128

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(feature_size, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 2),
        )

    def forward(self, x):
        rgb_features = self.backbone(
            self.normalize(x)
        )

        if self.hybrid:
            fft_features = self.frequency_branch(x)

            rgb_features = torch.cat(
                [rgb_features, fft_features],
                dim=1,
            )

        return self.classifier(rgb_features)


def build_model(name, pretrained=True):
    if name == "cnn":
        return CustomCNN()

    if name == "efficientnet":
        return EfficientNetDetector(
            pretrained=pretrained,
            hybrid=False,
        )

    if name == "hybrid":
        return EfficientNetDetector(
            pretrained=pretrained,
            hybrid=True,
        )

    raise ValueError(f"Bilinmeyen model: {name}")


if __name__ == "__main__":
    torch.set_num_threads(4)

    dummy = torch.rand(2, 3, 224, 224)

    for name in [
        "cnn",
        "efficientnet",
        "hybrid",
    ]:
        model = build_model(
            name,
            pretrained=False,
        )

        model.eval()

        with torch.inference_mode():
            output = model(dummy)

        parameters = sum(
            p.numel()
            for p in model.parameters()
        )

        print(
            f"{name}: "
            f"output={tuple(output.shape)}, "
            f"parameters={parameters:,}"
        )