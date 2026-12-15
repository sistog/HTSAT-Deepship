"""Read the existing DeepShip JSON manifests."""

import json
from pathlib import Path

import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset


CLASS_TO_IDX = {"Cargo": 0, "Passengership": 1, "Tanker": 2, "Tug": 3}
SAMPLE_RATE = 16000
CLIP_SAMPLES = 3 * SAMPLE_RATE


class DeepShipDataset(Dataset):
    def __init__(self, manifest, class_to_idx=None):
        manifest = Path(manifest).expanduser().absolute()
        with manifest.open(encoding="utf-8") as stream:
            payload = json.load(stream)
        self.class_to_idx = payload.get("class_to_idx", class_to_idx or CLASS_TO_IDX)
        indexes = self.class_to_idx.values()
        if (len(self.class_to_idx) < 2 or any(type(index) is not int for index in indexes)
                or sorted(indexes) != list(range(len(self.class_to_idx)))):
            raise ValueError(f"Invalid class_to_idx in {manifest}")
        if class_to_idx is not None and self.class_to_idx != class_to_idx:
            raise ValueError(f"Class mapping differs from training in {manifest}")
        rows = payload["data"]
        self.samples = [
            (manifest.parent / row["wav"], self.class_to_idx[row["labels"]])
            for row in rows
        ]
        if not self.samples:
            raise ValueError(f"No audio entries in {manifest}")
        self.resamplers = {}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        return load_waveform(path, self.resamplers), label


def load_waveform(path, resamplers):
    """Load the same fixed-length mono waveform for training and inference."""
    try:
        audio, rate = torchaudio.load(str(path))
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(f"Cannot load audio: {path}") from exc
    if audio.numel() == 0:
        raise ValueError(f"Empty audio: {path}")
    waveform = audio.mean(dim=0)
    if rate != SAMPLE_RATE:
        if rate not in resamplers:
            resamplers[rate] = torchaudio.transforms.Resample(rate, SAMPLE_RATE)
        waveform = resamplers[rate](waveform)
    waveform = waveform[:CLIP_SAMPLES]
    return F.pad(waveform, (0, CLIP_SAMPLES - waveform.numel()))
