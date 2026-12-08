
from __future__ import annotations

import csv
import os
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
EXR_EXTS = {".exr", ".hdr"}


def _read_pairs(manifest: Path) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    with manifest.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"input", "target"}.issubset(reader.fieldnames):
            raise ValueError("Manifest CSV must have columns named 'input' and 'target'.")
        for row in reader:
            src = Path(row["input"].strip())
            dst = Path(row["target"].strip())
            if not src.is_absolute():
                src = manifest.parent / src
            if not dst.is_absolute():
                dst = manifest.parent / dst
            pairs.append((src, dst))
    return pairs


def discover_pairs(input_dir: Path, target_dir: Path) -> list[tuple[Path, Path]]:
    """Pair files by relative path and stem; target extension may differ."""
    targets: dict[str, Path] = {}
    for path in target_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in EXR_EXTS:
            rel = path.relative_to(target_dir).with_suffix("").as_posix().casefold()
            targets[rel] = path

    pairs = []
    missing = []
    for src in sorted(input_dir.rglob("*")):
        if not src.is_file() or src.suffix.lower() not in IMAGE_EXTS:
            continue
        rel = src.relative_to(input_dir).with_suffix("").as_posix().casefold()
        dst = targets.get(rel)
        if dst is None:
            # Also accept flat output directories that preserve only the stem.
            dst = targets.get(src.stem.casefold())
        if dst is None:
            missing.append(src)
        else:
            pairs.append((src, dst))
    if missing:
        sample = ", ".join(str(p) for p in missing[:5])
        raise ValueError(f"No matching EXR found for {len(missing)} input image(s), e.g. {sample}")
    if not pairs:
        raise ValueError(f"No paired images found under {input_dir} and {target_dir}.")
    return pairs


def _square_rgb(path: Path, size: int) -> torch.Tensor:
    with Image.open(path) as image:
        image = image.convert("RGB")
        arr = np.asarray(image, dtype=np.uint8)
    h, w = arr.shape[:2]
    side = max(h, w)
    top = (side - h) // 2
    bottom = side - h - top
    left = (side - w) // 2
    right = side - w - left
    # Reflection padding avoids adding large artificial black borders.
    mode = "reflect" if min(h, w) > 1 else "edge"
    arr = np.pad(arr, ((top, bottom), (left, right), (0, 0)), mode=mode)
    image = Image.fromarray(arr).resize((size, size), Image.Resampling.BILINEAR)
    tensor = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0)
    return tensor.permute(2, 0, 1).contiguous()


def _read_hdr(path: Path, height: int, width: int) -> torch.Tensor:
    hdr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if hdr is None:
        raise RuntimeError(
            f"Could not read {path}. Install an OpenCV build with OpenEXR support, "
            "or convert the target to a supported HDR format."
        )
    if hdr.ndim == 2:
        hdr = np.repeat(hdr[..., None], 3, axis=2)
    if hdr.shape[2] >= 3:
        hdr = hdr[..., :3][:, :, ::-1]  # OpenCV BGR -> RGB
    else:
        raise ValueError(f"Expected an RGB HDR map, got shape {hdr.shape} from {path}")
    hdr = np.nan_to_num(hdr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    hdr = np.maximum(hdr, 0.0)
    # Keep longitude/latitude sampling intact by resizing the 2:1 map directly.
    hdr = cv2.resize(hdr, (width, height), interpolation=cv2.INTER_AREA)
    log_hdr = np.log1p(hdr)
    return torch.from_numpy(log_hdr).permute(2, 0, 1).contiguous()


class PairedEnvMapDataset(Dataset):
    def __init__(
        self,
        input_dir: str | Path | None = None,
        target_dir: str | Path | None = None,
        manifest: str | Path | None = None,
        input_size: int = 256,
        map_height: int = 256,
        map_width: int = 512,
    ) -> None:
        if manifest:
            self.pairs = _read_pairs(Path(manifest))
        elif input_dir and target_dir:
            self.pairs = discover_pairs(Path(input_dir), Path(target_dir))
        else:
            raise ValueError("Provide either --manifest or both --input-dir and --target-dir.")
        self.input_size = input_size
        self.map_height = map_height
        self.map_width = map_width

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, target_path = self.pairs[index]
        image = _square_rgb(image_path, self.input_size)
        target = _read_hdr(target_path, self.map_height, self.map_width)
        return image, target
