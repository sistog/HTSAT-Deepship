"""Train the original HTS-AT architecture on DeepShip."""

import argparse
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import CLASS_TO_IDX, SAMPLE_RATE, DeepShipDataset
from model.htsat import HTSAT_Swin_Transformer


MANIFEST_DIR = Path(__file__).resolve().parent.parent / "Qiandao/src/datafiles"


def build_model(num_classes=len(CLASS_TO_IDX)):
    config = SimpleNamespace(
        sample_rate=SAMPLE_RATE, window_size=1024, hop_size=320,
        mel_bins=64, fmin=50, fmax=SAMPLE_RATE // 2, enable_tscam=True,
        htsat_attn_heatmap=False, loss_type="clip_ce", enable_repeat_mode=False,
    )
    return HTSAT_Swin_Transformer(
        spec_size=256, patch_size=4, in_chans=1, num_classes=num_classes,
        window_size=8, config=config, depths=[2, 2, 6, 2], embed_dim=96,
        patch_stride=(4, 4), num_heads=[4, 8, 16, 32],
    )


def load_pretrained(model, path):
    # Lightning checkpoints can contain metadata beyond tensors.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    source = checkpoint.get("state_dict", checkpoint)
    model_state = model.state_dict()
    excluded = ("head.", "tscam_conv.", "spectrogram_extractor.", "logmel_extractor.")
    weights = {}
    for name, value in source.items():
        name = name.removeprefix("sed_model.")
        if (not name.startswith(excluded) and name in model_state
                and torch.is_tensor(value) and value.shape == model_state[name].shape):
            weights[name] = value
    if not any(name.startswith("layers.") and name.endswith(".weight") for name in weights):
        raise ValueError(f"No compatible HTS-AT backbone weights in {path}")
    model.load_state_dict(weights, strict=False)
    print(f"Loaded {len(weights)} pretrained tensors from {path}", flush=True)


def run_epoch(model, loader, criterion, device, description, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    count = 0
    with torch.set_grad_enabled(training), tqdm(loader, desc=description, unit="batch") as batches:
        for waveform, labels in batches:
            waveform = waveform.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(waveform)["clipwise_output"]
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            count += labels.numel()
            loss_sum += loss.detach() * labels.numel()
            correct += (logits.detach().argmax(dim=1) == labels).sum()
    return loss_sum.item() / count, correct.item() / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-json", type=Path, default=MANIFEST_DIR / "deepship_train_data.json")
    evaluation = parser.add_mutually_exclusive_group()
    evaluation.add_argument("--val-json", type=Path, help="Evaluate each epoch and select best weights")
    evaluation.add_argument("--test-json", type=Path, help="Evaluate the final model once after training")
    parser.add_argument("--pretrained", type=Path, help="Optional trusted HTS-AT checkpoint")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/deepship"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=970131)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("epochs and batch size must be positive; workers must be nonnegative")
    if args.lr <= 0 or not math.isfinite(args.lr):
        parser.error("learning rate must be finite and positive")
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    torch.manual_seed(args.seed)
    train_data = DeepShipDataset(args.train_json)
    if args.val_json is None and args.test_json is None:
        args.val_json = MANIFEST_DIR / "deepship_eval_data.json"
    eval_data = DeepShipDataset(args.test_json or args.val_json, train_data.class_to_idx)
    eval_split = "test" if args.test_json is not None else "validation"
    loader_options = dict(
        batch_size=args.batch_size, num_workers=args.num_workers,
        pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0,
    )
    train_loader = DataLoader(train_data, shuffle=True, **loader_options)
    eval_loader = DataLoader(eval_data, shuffle=False, **loader_options)

    model = build_model(len(train_data.class_to_idx))
    if args.pretrained is not None:
        load_pretrained(model, args.pretrained)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    try:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Choose a new output directory: {args.output_dir}")
    config = {**vars(args), "class_to_idx": train_data.class_to_idx, "device": str(device)}
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2, default=str) + "\n", encoding="utf-8",
    )
    print(f"Device {device} | train {len(train_data)} | {eval_split} {len(eval_data)}", flush=True)
    best_val_loss = math.inf
    with (args.output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if args.test_json is None:
            writer.writerow(("epoch", "train_loss", "train_acc", "val_loss", "val_acc"))
        else:
            writer.writerow(("epoch", "train_loss", "train_acc", "test_loss", "test_acc"))
        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = run_epoch(
                model, train_loader, criterion, device, f"Epoch {epoch} train", optimizer,
            )
            print(
                f"Epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f} | train_acc={train_acc:.2%}",
                flush=True,
            )
            if args.test_json is None:
                val_loss, val_acc = run_epoch(
                    model, eval_loader, criterion, device, f"Epoch {epoch} validation",
                )
                writer.writerow((epoch, train_loss, train_acc, val_loss, val_acc))
                print(f"Validation | val_loss={val_loss:.4f} | val_acc={val_acc:.2%}", flush=True)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    torch.save(model.state_dict(), args.output_dir / "best_model.pth")
            else:
                writer.writerow((epoch, train_loss, train_acc, "", ""))
            stream.flush()

        if args.test_json is not None:
            torch.save(model.state_dict(), args.output_dir / "final_model.pth")
            test_loss, test_acc = run_epoch(model, eval_loader, criterion, device, "Final test")
            writer.writerow((args.epochs, "", "", test_loss, test_acc))
            print(f"Test | test_loss={test_loss:.4f} | test_acc={test_acc:.2%}", flush=True)



if __name__ == "__main__":
    main()
