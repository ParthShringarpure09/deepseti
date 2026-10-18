"""Read already-normalized Fine V2 `.npy` frame shards without re-normalizing.

Only folders explicitly passed by the train/validation config can be read.
Every item returns a one-element tuple, matching the original ViT-MAE
trainer's `TensorDataset` interface: (tensor shaped [1,16,4096],).
"""
from __future__ import annotations

from bisect import bisect_right
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

FRAME_SHAPE = (16, 4096)


class FineV2ShardedDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        expected_frames: int,
        max_frames: int | None = None,
    ) -> None:
        self.root = Path(root)
        frame_dir = self.root / "frames"
        if not (self.root / "metadata.csv").is_file():
            raise FileNotFoundError(f"Missing split metadata: {self.root / 'metadata.csv'}")
        if not frame_dir.is_dir():
            raise FileNotFoundError(f"Missing frame directory: {frame_dir}")
        self.files = sorted(frame_dir.glob("*.npy"))
        if not self.files:
            raise ValueError(f"No .npy shards found: {frame_dir}")

        self.offsets = [0]
        for file in self.files:
            shard = np.load(file, mmap_mode="r", allow_pickle=False)
            if shard.ndim != 3 or tuple(shard.shape[1:]) != FRAME_SHAPE:
                raise ValueError(f"Unexpected frame shape in {file}: {shard.shape}")
            if shard.dtype != np.float32:
                raise ValueError(f"Expected float32 frames in {file}; got {shard.dtype}")
            self.offsets.append(self.offsets[-1] + len(shard))
            del shard

        total = self.offsets[-1]
        if total != expected_frames:
            raise ValueError(
                f"Expected {expected_frames} frames in {frame_dir}, found {total}"
            )
        if max_frames is not None:
            if not (1 <= int(max_frames) <= total):
                raise ValueError(f"Invalid max_frames={max_frames} for {total} frames")
            self.length = int(max_frames)
        else:
            self.length = total
        # Limit open memory maps without loading full (~4.6 GiB) dataset into RAM.
        self._cache: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[torch.Tensor]:
        if not (0 <= index < self.length):
            raise IndexError(index)
        shard_idx = bisect_right(self.offsets, index) - 1
        local_idx = index - self.offsets[shard_idx]
        if shard_idx not in self._cache:
            if len(self._cache) >= 16:
                self._cache.pop(next(iter(self._cache)))
            self._cache[shard_idx] = np.load(
                self.files[shard_idx], mmap_mode="r", allow_pickle=False
            )
        # Copy out of the read-only memory map before creating a PyTorch tensor.
        frame = np.array(self._cache[shard_idx][local_idx], dtype=np.float32, copy=True)
        if not np.isfinite(frame).all():
            raise ValueError(f"Non-finite values: {self.files[shard_idx]}, index {local_idx}")
        return (torch.from_numpy(frame).unsqueeze(0),)
