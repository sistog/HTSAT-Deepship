"""Run HTS-AT inference on a WAV file or a JSON manifest."""

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

from dataset import CLASS_TO_IDX, load_waveform
from train import build_model


def read_inputs(audio, manifest):
    if audio is not None:
        return [(audio, str(audio), None)], None

    with manifest.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    samples = []
    for index, row in enumerate(payload["data"], start=1):
        wav = row.get("wav")
        label = row.get("labels")
        if not isinstance(wav, str) or not wav.strip():
            raise ValueError(f"{manifest}: entry {index} requires a nonempty wav path")
        if label is not None and not isinstance(label, str):
            raise ValueError(f"{manifest}: entry {index} label must be a string or null")
        samples.append((manifest.parent / wav, wav, label or None))
    if not samples:
        raise ValueError(f"No audio entries in {manifest}")
    return samples, payload.get("class_to_idx")


def read_class_mapping(checkpoint, config_path, manifest_mapping):
    if config_path is None:
        adjacent = checkpoint.with_name("config.json")
        if adjacent.is_file():
            config_path = adjacent

    if config_path is not None:
        with config_path.open(encoding="utf-8") as stream:
            mapping = json.load(stream)["class_to_idx"]
        if manifest_mapping is not None and mapping != manifest_mapping:
            raise ValueError("Manifest class_to_idx differs from the checkpoint configuration")
    else:
        mapping = CLASS_TO_IDX if manifest_mapping is None else manifest_mapping

    if (
        not isinstance(mapping, dict) or len(mapping) < 2
        or any(type(index) is not int for index in mapping.values())
        or sorted(mapping.values()) != list(range(len(mapping)))
    ):
        raise ValueError("class_to_idx must map at least two classes to consecutive integers from 0")
    return mapping


@torch.inference_mode()
def predict(model, samples, class_to_idx, device, batch_size):
    class_names = {index: name for name, index in class_to_idx.items()}
    resamplers = {}
    predictions = []
    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        waveforms = torch.stack([load_waveform(path, resamplers) for path, _, _ in batch])
        logits = model(waveforms.to(device))["clipwise_output"]
        scores, indices = logits.softmax(dim=1).max(dim=1)
        for (_, wav, label), score, index in zip(batch, scores.cpu().tolist(), indices.cpu().tolist()):
            predicted = class_names[index]
            correct = None if label is None else int(predicted == label)
            predictions.append((wav, predicted, score, label, correct))
    return predictions


def write_predictions(stream, predictions):
    writer = csv.writer(stream)
    writer.writerow(("wav", "predicted_label", "confidence", "true_label", "correct"))
    writer.writerows(predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--audio", type=Path, help="One WAV file")
    inputs.add_argument("--json", dest="manifest", type=Path, help="JSON manifest with optional labels")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained model .pth file")
    parser.add_argument("--config", type=Path, help="Training config.json containing class_to_idx")
    parser.add_argument("--output", type=Path, help="Write predictions to a new CSV instead of stdout")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.output is not None and args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    try:
        samples, manifest_mapping = read_inputs(args.audio, args.manifest)
        class_to_idx = read_class_mapping(args.checkpoint, args.config, manifest_mapping)
        for _, wav, label in samples:
            if label is not None and label not in class_to_idx:
                raise ValueError(f"Unknown label {label!r} for {wav}")
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model = build_model(len(class_to_idx))
        model.load_state_dict(state)
        model.to(device).eval()
        predictions = predict(model, samples, class_to_idx, device, args.batch_size)
        if args.output is None:
            write_predictions(sys.stdout, predictions)
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8", newline="") as stream:
                write_predictions(stream, predictions)
            print(f"Predictions: {args.output}", file=sys.stderr)
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Inference failed: {exc}\n")

    labeled = [row[-1] for row in predictions if row[-1] is not None]
    print(f"Samples: {len(predictions)} | Labeled: {len(labeled)}", file=sys.stderr)
    if labeled:
        correct = sum(labeled)
        print(f"Accuracy: {correct / len(labeled):.2%} ({correct}/{len(labeled)})", file=sys.stderr)


if __name__ == "__main__":
    main()
