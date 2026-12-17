import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import (
    efficientnet_b0,
    EfficientNet_B0_Weights,
)

from models import RGBNormalization


# ==================================================
# SRM - NOISE RESIDUAL FILTERS
# ==================================================

class SRMFilterBank(nn.Module):

    def __init__(self):

        super().__init__()

        kernel1 = torch.tensor([

            [0,  0,  0,  0, 0],
            [0, -1,  2, -1, 0],
            [0,  2, -4,  2, 0],
            [0, -1,  2, -1, 0],
            [0,  0,  0,  0, 0],

        ], dtype=torch.float32) / 4.0

        kernel2 = torch.tensor([

            [-1,  2,  -2,  2, -1],
            [ 2, -6,   8, -6,  2],
            [-2,  8, -12,  8, -2],
            [ 2, -6,   8, -6,  2],
            [-1,  2,  -2,  2, -1],

        ], dtype=torch.float32) / 12.0

        kernel3 = torch.tensor([

            [0, 0,  0, 0, 0],
            [0, 0,  0, 0, 0],
            [0, 1, -2, 1, 0],
            [0, 0,  0, 0, 0],
            [0, 0,  0, 0, 0],

        ], dtype=torch.float32) / 2.0

        kernels = torch.stack([
            kernel1,
            kernel2,
            kernel3,
        ]).unsqueeze(1)

        self.register_buffer(
            "kernels",
            kernels,
        )

    def forward(self, x):

        with torch.autocast(
            device_type=x.device.type,
            enabled=False,
        ):

            x = x.float()

            gray = (

                0.299 * x[:, 0:1]

                + 0.587 * x[:, 1:2]

                + 0.114 * x[:, 2:3]
            )

            gray = gray * 255.0

            gray = F.pad(
                gray,
                (2, 2, 2, 2),
                mode="reflect",
            )

            residual = F.conv2d(
                gray,
                self.kernels,
            )

            residual = torch.clamp(
                residual,
                min=-3.0,
                max=3.0,
            ) / 3.0

        return residual


# ==================================================
# SRM CNN BRANCH
# ==================================================

def residual_block(
    in_channels,
    out_channels,
):

    return nn.Sequential(

        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        ),

        nn.BatchNorm2d(out_channels),

        nn.GELU(),

        nn.MaxPool2d(2),
    )


class SRMBranch(nn.Module):

    def __init__(self):

        super().__init__()

        self.filters = SRMFilterBank()

        self.features = nn.Sequential(

            residual_block(3, 32),

            residual_block(32, 64),

            residual_block(64, 128),

            residual_block(128, 256),

            nn.AdaptiveAvgPool2d(1),

            nn.Flatten(),

            nn.LayerNorm(256),
        )

    def forward(self, x):

        residual = self.filters(x)

        return self.features(residual)


# ==================================================
# GATED FEATURE FUSION
# ==================================================

class GatedFusion(nn.Module):

    def __init__(self, feature_dim=256):

        super().__init__()

        self.gate = nn.Linear(
            feature_dim * 2,
            feature_dim,
        )

        nn.init.zeros_(self.gate.bias)

        self.normalize = nn.LayerNorm(
            feature_dim
        )

    def forward(
        self,
        rgb_features,
        residual_features,
    ):

        combined = torch.cat(

            [
                rgb_features,
                residual_features,
            ],

            dim=1,
        )

        gate_weights = torch.sigmoid(
            self.gate(combined)
        )

        fused = (

            gate_weights * rgb_features

            + (1.0 - gate_weights)
            * residual_features
        )

        return (
            self.normalize(fused),
            gate_weights,
        )


# ==================================================
# V2 DEEPFAKE DETECTOR
# ==================================================

class DeepfakeDetectorV2(nn.Module):

    def __init__(

        self,

        mode="srm_gated",

        pretrained=True,

    ):

        super().__init__()

        if mode not in [
            "rgb_v2",
            "srm_concat",
            "srm_gated",
        ]:
            raise ValueError(
                f"Bilinmeyen model: {mode}"
            )

        self.mode = mode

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
            self.backbone
            .classifier[1]
            .in_features
        )

        self.backbone.classifier = nn.Identity()

        self.rgb_projection = nn.Sequential(

            nn.Linear(
                feature_size,
                256,
            ),

            nn.LayerNorm(256),

            nn.GELU(),
        )

        if mode != "rgb_v2":

            self.srm_branch = SRMBranch()

        if mode == "srm_concat":

            self.fusion = nn.Sequential(

                nn.Linear(512, 256),

                nn.LayerNorm(256),

                nn.GELU(),
            )

        elif mode == "srm_gated":

            self.fusion = GatedFusion(256)

        self.classifier = nn.Sequential(

            nn.Dropout(0.3),

            nn.Linear(256, 2),
        )

    def extract_features(
        self,
        x,
        return_gate=False,
    ):

        rgb_features = self.backbone(
            self.normalize(x)
        )

        rgb_features = self.rgb_projection(
            rgb_features
        )

        gate_weights = None

        if self.mode == "rgb_v2":

            fused = rgb_features

        else:

            residual_features = self.srm_branch(x)

            if self.mode == "srm_concat":

                combined = torch.cat(

                    [
                        rgb_features,
                        residual_features,
                    ],

                    dim=1,
                )

                fused = self.fusion(combined)

            else:

                fused, gate_weights = self.fusion(

                    rgb_features,

                    residual_features,
                )

        if return_gate:

            return fused, gate_weights

        return fused

    def forward(self, x):

        features = self.extract_features(x)

        return self.classifier(features)


# ==================================================
# MODEL FACTORY
# ==================================================

V2_MODELS = [

    "rgb_v2",

    "srm_concat",

    "srm_gated",
]


def build_v2_model(

    name,

    pretrained=True,

):

    return DeepfakeDetectorV2(

        mode=name,

        pretrained=pretrained,
    )


# ==================================================
# SMOKE TEST
# ==================================================

if __name__ == "__main__":

    torch.set_num_threads(4)

    dummy = torch.rand(
        2, 3, 224, 224
    )

    for name in V2_MODELS:

        model = build_v2_model(

            name,

            pretrained=False,
        )

        model.eval()

        with torch.inference_mode():

            features, gate = model.extract_features(

                dummy,

                return_gate=True,
            )

            output = model(dummy)

        parameters = sum(

            parameter.numel()

            for parameter in model.parameters()
        )

        print("=" * 50)

        print(f"Model: {name}")

        print(
            f"Features: {tuple(features.shape)}"
        )

        print(
            f"Output: {tuple(output.shape)}"
        )

        print(
            f"Parameters: {parameters:,}"
        )

        if gate is not None:

            print(
                f"Gate: {tuple(gate.shape)}"
            )

            print(
                f"Mean RGB gate: "
                f"{gate.mean().item():.4f}"
            )

        assert output.shape == (2, 2)

        assert features.shape == (2, 256)

    print("\nTÜM V2 MODELLERİ HAZIR.")