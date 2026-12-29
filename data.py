"""Places365-Standard EasyFormat: train/ and val/ category directories."""

from pathlib import Path

import torch
from torchvision import datasets, transforms


def get_dataset(args):
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train = datasets.ImageFolder(
        Path(args.data) / "train",
        transforms.Compose(
            [
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ]
        ),
    )
    val = datasets.ImageFolder(
        Path(args.data) / "val",
        transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                normalize,
            ]
        ),
    )
    if train.class_to_idx != val.class_to_idx:
        raise ValueError("Train and validation class mappings differ")
    if len(train.classes) != args.num_classes:
        raise ValueError(
            f"Expected {args.num_classes} classes, found {len(train.classes)}"
        )
    loader_options = dict(
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=str(args.device).startswith("cuda"),
    )
    return (
        torch.utils.data.DataLoader(train, shuffle=True, **loader_options),
        torch.utils.data.DataLoader(val, shuffle=False, **loader_options),
    )
