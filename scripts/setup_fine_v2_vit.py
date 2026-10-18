"""Create additive Fine V2 ViT-MAE files in an existing DeepSeti repository.

Run from the repository root using the project's Python environment:
    python setup_fine_v2_vit.py

The original ViT-MAE runner and its existing configurations are NOT modified.
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path.cwd()
ORIGINAL_RUNNER = ROOT / "scripts/train_vit_mae.py"
ORIGINAL_CONFIG = ROOT / "configs/experiments/vit_mae_v2_large_data.yaml"
NEW_RUNNER = ROOT / "scripts/train_vit_mae_fine_v2.py"
DATASET_FILE = ROOT / "src/deepseti/training/fine_v2_dataset.py"
FULL_CONFIG = ROOT / "configs/experiments/vit_mae_fine_v2.yaml"
SMOKE_CONFIG = ROOT / "configs/experiments/vit_mae_fine_v2_smoke.yaml"

DATASET_SOURCE = '''"""Read already-normalized Fine V2 `.npy` frame shards without re-normalizing.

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
'''

NEW_DATA_BLOCK = '''    # Fine V2: real pre-normalized spectrogram frames only. NO synthetic data.
    # The original raw-observation trainer remains in train_vit_mae.py.
    if data_cfg.get("source") != "fine_v2":
        raise ValueError("This runner requires data.source: fine_v2")
    if Path(data_cfg["train_root"]).as_posix() != "data/processed/fine_v2/train":
        raise ValueError("Unexpected train_root; refusing to train on a different split")
    if Path(data_cfg["validation_root"]).as_posix() != "data/processed/fine_v2/validation":
        raise ValueError("Unexpected validation_root; refusing to load another split")

    print("Loading Fine V2 TRAIN (real normal-only) shards...")
    train_dataset = FineV2ShardedDataset(
        data_cfg["train_root"],
        expected_frames=int(data_cfg["expected_train_frames"]),
        max_frames=data_cfg.get("max_train_frames"),
    )
    print("Loading Fine V2 CLEAN VALIDATION shards...")
    val_dataset = FineV2ShardedDataset(
        data_cfg["validation_root"],
        expected_frames=int(data_cfg["expected_validation_frames"]),
        max_frames=data_cfg.get("max_validation_frames"),
    )
    overlapping_names = {p.name for p in train_dataset.files} & {
        p.name for p in val_dataset.files
    }
    if overlapping_names:
        raise ValueError(f"Train/validation shard filenames overlap: {sorted(overlapping_names)[:5]}")
    print(f"Fine V2 frames: train={len(train_dataset)}, clean validation={len(val_dataset)}")

'''


def main() -> None:
    if not ORIGINAL_RUNNER.is_file() or not ORIGINAL_CONFIG.is_file():
        raise SystemExit(
            "Run this script from the DeepSeti repository root, where scripts/ "
            "and configs/experiments/ already exist."
        )
    generated = [NEW_RUNNER, DATASET_FILE, FULL_CONFIG, SMOKE_CONFIG]
    existing = [str(p.relative_to(ROOT)) for p in generated if p.exists()]
    if existing:
        raise SystemExit(
            "Refusing to overwrite existing files: " + ", ".join(existing)
        )

    old_source = ORIGINAL_RUNNER.read_text(encoding="utf-8")
    import_anchor = "from deepseti.utils.device import detect_device\n"
    start_marker = "    # Data loading\n"
    end_marker = "    # Generator seeded separately"
    for marker in [import_anchor, start_marker, end_marker]:
        if old_source.count(marker) != 1:
            raise SystemExit(
                f"The current ViT-MAE trainer is different from the inspected "
                f"version (expected one occurrence of {marker!r}). No files changed."
            )
    start = old_source.index(start_marker)
    end = old_source.index(end_marker, start)
    old_block = old_source[start:end]
    for expected in ["load_split_frame_pool(", "normalize_frames(raw_train)", "TensorDataset("]:
        if expected not in old_block:
            raise SystemExit(f"Cannot safely replace old data loader: {expected!r} not found")

    new_runner = old_source.replace(
        import_anchor,
        import_anchor + "from deepseti.training.fine_v2_dataset import FineV2ShardedDataset\n",
        1,
    )
    # Use an exact replacement so other original trainer functionality survives.
    new_runner = new_runner.replace(old_block, NEW_DATA_BLOCK, 1)
    new_runner = (
        "# Fine V2 adapter: training source code retained from train_vit_mae.py.\n"
        "# Usage: python scripts/train_vit_mae_fine_v2.py --config "
        "configs/experiments/vit_mae_fine_v2.yaml\n\n"
        + new_runner
    )

    with ORIGINAL_CONFIG.open("r", encoding="utf-8") as f:
        full = yaml.safe_load(f)
    for key in ("experiment", "model", "data", "training", "output"):
        if key not in full:
            raise SystemExit(f"Original ViT config has no {key} section")
    full["experiment"]["name"] = "vit_mae_fine_v2"
    full["data"] = {
        "source": "fine_v2",
        "train_root": "data/processed/fine_v2/train",
        "validation_root": "data/processed/fine_v2/validation",
        "expected_train_frames": 15120,
        "expected_validation_frames": 3780,
    }
    full["output"]["checkpoint_dir"] = "results/checkpoints/vit_mae_fine_v2"
    full["output"]["log_file"] = "results/logs/vit_mae_fine_v2/train.log"

    smoke = copy.deepcopy(full)
    smoke["experiment"]["name"] = "vit_mae_fine_v2_smoke"
    smoke["training"]["epochs"] = 1
    smoke["data"]["max_train_frames"] = 32
    smoke["data"]["max_validation_frames"] = 16
    smoke["output"]["checkpoint_dir"] = "results/checkpoints/vit_mae_fine_v2_smoke"
    smoke["output"]["log_file"] = "results/logs/vit_mae_fine_v2_smoke/train.log"

    DATASET_FILE.write_text(DATASET_SOURCE, encoding="utf-8")
    NEW_RUNNER.write_text(new_runner, encoding="utf-8")
    FULL_CONFIG.write_text(yaml.safe_dump(full, sort_keys=False), encoding="utf-8")
    SMOKE_CONFIG.write_text(yaml.safe_dump(smoke, sort_keys=False), encoding="utf-8")
    print("Created four additive files (existing trainer and configs untouched):")
    for p in generated:
        print(f"  {p.relative_to(ROOT)}")
    print("\nDo not start full training until the Fine V2 smoke test passes.")


if __name__ == "__main__":
    main()
