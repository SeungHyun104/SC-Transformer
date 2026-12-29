"""Train or evaluate SC-Transformer using the supplied archive's CLI defaults."""

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data import get_dataset
from models.sc_transformer import build_model


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("places365standard_easyformat"))
    p.add_argument(
        "--backbone", "-a", choices=["resnet18", "resnet50"], default="resnet18"
    )
    p.add_argument("--backbone-weights", type=Path)
    p.add_argument(
        "--random-backbone", action="store_true", help="Only for synthetic smoke tests"
    )
    p.add_argument("--num-classes", "--num_classes", type=int, default=365)
    p.add_argument("--hidden-dim", "--hidden_dim", type=int, default=256)
    p.add_argument("--dim-feedforward", "--dim_feedforward", type=int, default=2048)
    p.add_argument("--nheads", type=int, default=8)
    p.add_argument("--enc-layers", "--enc_layers", type=int, default=1)
    p.add_argument("--dec-layers", "--dec_layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--pre-norm", "--pre_norm", action="store_true")
    p.add_argument("--patch-size", "--patch_size", type=int, default=16)
    p.add_argument("--num-queries", type=int, default=1)
    p.add_argument("--decoder-output", choices=("first", "last"), default="first")
    p.add_argument(
        "--embedding-mode", choices=("both", "spatial", "channel"), default="both"
    )
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", "--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", "--weight_decay", "--wd", type=float, default=1e-2)
    p.add_argument("--lr-drop", "--lr_drop", type=int, default=60)
    p.add_argument("--clip-max-norm", "--clip_max_norm", type=float, default=0.1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--print-freq", "--print_freq", type=int, default=40)
    p.add_argument(
        "--output-dir", "--output_dir", type=Path, default=Path("runs/experiment")
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--resume", type=Path, help="Resume a checkpoint written by this implementation"
    )
    p.add_argument("--eval", action="store_true", help="Evaluate a saved checkpoint")
    p.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a synthetic forward and backward pass",
    )
    return p


def metrics(logits, target):
    pred = logits.topk(min(5, logits.shape[1]), dim=1).indices
    hits = pred.eq(target[:, None])
    return torch.stack([hits[:, 0].float().sum(), hits.any(dim=1).float().sum()])


def run_epoch(
    loader, model, criterion, device, optimizer=None, clip=0.1, print_freq=40
):
    train = optimizer is not None
    model.train(train)
    model.backbone.eval()
    total_loss = total_top1 = total_top5 = count = 0
    with torch.set_grad_enabled(train):
        for step, (images, labels) in enumerate(loader):
            images, labels = images.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            if train:
                loss.backward()
                if clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
            n = labels.numel()
            count += n
            total_loss += loss.item() * n
            top1, top5 = metrics(logits.detach(), labels).tolist()
            total_top1 += top1
            total_top5 += top5
            if print_freq and step % print_freq == 0:
                print(
                    f"{'train' if train else 'val'} [{step}/{len(loader)}] loss={loss.item():.4f}"
                )
    if not count:
        raise ValueError("Empty dataloader")
    return total_loss / count, total_top1 * 100 / count, total_top5 * 100 / count


def config_for_checkpoint(args):
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.smoke_test:
        args.random_backbone = True
    if args.eval and not args.resume:
        raise ValueError("--eval requires --resume")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = build_model(args).to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    if args.smoke_test:
        model.train()
        model.backbone.eval()
        inputs = torch.randn(2, 3, 224, 224, device=device)
        target = torch.tensor([0, 1], device=device)
        logits = model(inputs)
        loss = criterion(logits, target)
        loss.backward()
        assert logits.shape == (2, args.num_classes)
        assert torch.isfinite(logits).all()
        assert (
            model.input_proj.weight.grad is not None
            if args.embedding_mode == "spatial"
            else model.channel_proj.weight.grad is not None
        )
        assert all(p.grad is None for p in model.backbone.parameters())
        print(f"Smoke test passed: {tuple(logits.shape)}, loss={loss.item():.4f}")
        return
    if not args.eval:
        from adabelief_pytorch import AdaBelief

        optimizer = AdaBelief(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            eps=1e-16,
            betas=(0.9, 0.999),
            weight_decouple=True,
            rectify=True,
            fixed_decay=False,
            amsgrad=False,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=args.lr_drop, T_mult=2
        )
    start_epoch, best = 0, float("-inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        if not args.eval:
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["lr_scheduler"])
            start_epoch = checkpoint["epoch"] + 1
            best = checkpoint["best_prec1"]
    train, val = get_dataset(args)
    if args.eval:
        result = run_epoch(val, model, criterion, device, print_freq=args.print_freq)
        print("validation loss / top-1 / top-5:", result)
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "metrics.csv"
    if not args.resume and log_path.exists():
        raise FileExistsError(f"{log_path} already exists. Choose a new --output-dir.")
    for epoch in range(start_epoch, args.epochs):
        train_result = run_epoch(
            train,
            model,
            criterion,
            device,
            optimizer,
            args.clip_max_norm,
            args.print_freq,
        )
        val_result = run_epoch(
            val, model, criterion, device, print_freq=args.print_freq
        )
        scheduler.step()
        print(
            f"Epoch {epoch}: validation top-1={val_result[1]:.4f}, top-5={val_result[2]:.4f}"
        )
        is_best = val_result[1] > best
        best = max(best, val_result[1])
        state = {
            "epoch": epoch,
            "best_prec1": best,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": scheduler.state_dict(),
            "args": config_for_checkpoint(args),
        }
        torch.save(state, args.output_dir / "checkpoint_latest.pth")
        if is_best:
            torch.save(state, args.output_dir / "checkpoint_best.pth")
        new = not log_path.exists()
        with log_path.open("a", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(
                    [
                        "epoch",
                        "train_loss",
                        "train_top1",
                        "train_top5",
                        "val_loss",
                        "val_top1",
                        "val_top5",
                    ]
                )
            writer.writerow([epoch, *train_result, *val_result])


if __name__ == "__main__":
    main()
