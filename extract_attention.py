"""Export the decoder's spatial and channel attention for a single input image."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from models.sc_transformer import build_model
from train import build_parser


def decoder_attention(model, images, layer=-1):
    """Return logits and head-averaged decoder cross-attention (B,1,S)."""
    captured = []
    module = model.transformer.decoder.layers[layer].multihead_attn
    hook = module.register_forward_hook(lambda _m, _args, out: captured.append(out[1]))
    try:
        with torch.no_grad():
            logits = model(images)
    finally:
        hook.remove()
    if len(captured) != 1 or captured[0] is None:
        raise RuntimeError("Expected one cross-attention map")
    weights = captured[0][:, 0, :]
    spatial = weights[:, :49] if model.embedding_mode in ("both", "spatial") else None
    channel = weights[:, -49:] if model.embedding_mode in ("both", "channel") else None
    return logits, spatial, channel


def main():
    p = build_parser()
    p.add_argument("--image", type=Path, required=True)
    p.add_argument(
        "--layer",
        type=int,
        default=-1,
        help="Decoder layer index (default: last, as in paper)",
    )
    p.add_argument("--attention-output", type=Path, default=Path("attention.npz"))
    args = p.parse_args()
    if not args.resume:
        p.error("--resume is required (trained checkpoint)")
    device = torch.device(args.device)
    model = build_model(args).to(device).eval()
    checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    with Image.open(args.image) as im:
        x = transform(im.convert("RGB")).unsqueeze(0).to(device)
    logits, spatial, channel = decoder_attention(model, x, args.layer)
    out = {
        "logits": logits.cpu().numpy(),
        "predicted_class_index": logits.argmax(dim=1).cpu().numpy(),
    }
    if spatial is not None:
        out["spatial_attention"] = spatial.cpu().numpy().reshape(-1, 7, 7)
    if channel is not None:
        out["channel_attention"] = channel.cpu().numpy()
    args.attention_output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.attention_output, **out)
    print(f"Saved {args.attention_output}")


if __name__ == "__main__":
    main()
