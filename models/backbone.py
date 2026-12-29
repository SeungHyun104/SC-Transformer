"""Places365 ResNet feature extractor.

Preserves the original frozen BatchNorm and pre-pooling 7x7 features.
Pretrained weights are supplied explicitly rather than downloaded implicitly.
"""

from pathlib import Path

import torch
import torchvision.models as models
from torch import nn


class FrozenBatchNorm2d(nn.Module):
    def __init__(self, n):
        super().__init__()
        for name, value in (
            ("weight", torch.ones(n)),
            ("bias", torch.zeros(n)),
            ("running_mean", torch.zeros(n)),
            ("running_var", torch.ones(n)),
        ):
            self.register_buffer(name, value)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        state_dict.pop(prefix + "num_batches_tracked", None)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(self, x):
        w, b, mean, var = (
            getattr(self, key).reshape(1, -1, 1, 1)
            for key in ("weight", "bias", "running_mean", "running_var")
        )
        scale = w * (var + 1e-5).rsqrt()
        return x * scale + (b - mean * scale)


class BackboneBase(nn.Module):
    def __init__(self, backbone, num_channels):
        super().__init__()
        for p in backbone.parameters():
            p.requires_grad_(False)
        self.body = nn.Sequential(*list(backbone.children())[:-2])
        self.num_channels = num_channels

    def forward(self, x):
        return self.body(x)


def build_backbone(args):
    name = args.backbone
    if name not in ("resnet18", "resnet50"):
        raise ValueError("Supported backbones: resnet18 and resnet50")
    backbone = getattr(models, name)(
        weights=None, num_classes=365, norm_layer=FrozenBatchNorm2d
    )
    path = Path(args.backbone_weights or f"{name}_places365.pth.tar")
    if not args.random_backbone:
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing Places365 backbone weights: {path}. "
                "Supply --backbone-weights or use --random-backbone only for smoke tests."
            )
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        backbone.load_state_dict(state, strict=True)
    return BackboneBase(backbone, 512 if name == "resnet18" else 2048)
