"""SC-Transformer from the supplied scene-recognition implementation.

The shared DETR-style Transformer is retained. Default decoder selection
preserves the supplied archive; "last" explicitly follows paper Eq. (13).
"""

import torch
from torch import nn

from .backbone import build_backbone
from .position_encoding import build_position_encoding
from .transformer import build_transformer


class ClassificationHead(nn.Module):
    def __init__(self, hidden_dim, dim_feedforward, num_class):
        super().__init__()
        self.layer1 = nn.Linear(hidden_dim, dim_feedforward)
        self.dropout1 = nn.Dropout(0.1)
        self.gelu = nn.GELU()
        self.layer2 = nn.Linear(dim_feedforward, num_class)
        self.dropout2 = nn.Dropout(0.1)

    def forward(self, x):
        return self.dropout2(self.layer2(self.gelu(self.dropout1(self.layer1(x)))))


class SCTransformer(nn.Module):
    """SC-Transformer; parameter names retain original checkpoint compatibility."""

    def __init__(
        self, args, backbone, transformer, num_classes, num_queries, patch_size
    ):
        super().__init__()
        if num_queries != 1:
            raise ValueError("SC-Transformer uses one learned scene query")
        if patch_size <= 0:
            raise ValueError("patch size must be positive")
        self.backbone = backbone
        self.transformer = transformer
        self.hidden_dim = transformer.d_model
        self.num_queries = num_queries
        self.input_proj = nn.Conv2d(backbone.num_channels, self.hidden_dim, 1)
        self.query_embed = nn.Embedding(num_queries, self.hidden_dim)
        self.position_embedding = build_position_encoding(args)
        self.channel_proj = nn.Conv2d(backbone.num_channels, 49 * patch_size, 1)
        self.channel_embed = nn.Conv2d(patch_size, self.hidden_dim, 7)
        self.patch_size = patch_size
        self.decoder_output = args.decoder_output
        self.embedding_mode = args.embedding_mode
        self.MLP = ClassificationHead(
            self.hidden_dim, args.dim_feedforward, num_classes
        )
        if self.embedding_mode == "spatial":
            self.channel_proj.requires_grad_(False)
            self.channel_embed.requires_grad_(False)
        elif self.embedding_mode == "channel":
            self.input_proj.requires_grad_(False)

    def embed(self, features):
        if features.ndim != 4 or features.shape[-2:] != (7, 7):
            raise ValueError(
                "SC-Transformer expects 224x224 images / 7x7 backbone features"
            )
        spatial = self.input_proj(features).flatten(2)
        # The original implementation invokes the SAME 7x7 convolution once
        # for each consecutive channel patch; no separate patch weights.
        channel = torch.cat(
            [
                self.channel_embed(p).flatten(2)
                for p in self.channel_proj(features).split(self.patch_size, dim=1)
            ],
            dim=2,
        )
        return spatial, channel

    def forward_features(self, features):
        spatial, channel = self.embed(features)
        spatial_pos = self.position_embedding(spatial)
        channel_pos = self.position_embedding(channel)
        spatial_mask = torch.zeros(
            (spatial.shape[0], spatial.shape[-1]),
            dtype=torch.bool,
            device=spatial.device,
        )
        channel_mask = torch.zeros(
            (channel.shape[0], channel.shape[-1]),
            dtype=torch.bool,
            device=channel.device,
        )
        hs = self.transformer(
            spatial,
            channel,
            spatial_pos,
            channel_pos,
            spatial_mask,
            channel_mask,
            self.query_embed.weight,
            self.embedding_mode,
        )
        hs = hs[0] if self.decoder_output == "first" else hs[-1]
        return self.MLP(hs.mean(dim=1))

    def forward(self, samples):
        with torch.no_grad():
            features = self.backbone(samples)
        return self.forward_features(features)


def build_model(args):
    return SCTransformer(
        args,
        build_backbone(args),
        build_transformer(args),
        args.num_classes,
        args.num_queries,
        args.patch_size,
    )
