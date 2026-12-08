from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
import torch

from data import _square_rgb
from model import EnvMapStudent


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="Output .exr path")
    args = p.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["model_config"]
    model = EnvMapStudent(config["map_height"], config["map_width"])
    model.load_state_dict(checkpoint["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    image = _square_rgb(args.image, checkpoint["input_size"]).unsqueeze(0).to(device)
    with torch.inference_mode():
        pred_log = model(image)[0].float().cpu().numpy()
    hdr = np.expm1(np.clip(pred_log, 0.0, 15.0)).transpose(1, 2, 0)
    hdr = np.nan_to_num(hdr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), hdr[:, :, ::-1]):
        raise RuntimeError(f"Could not write {args.output}; check OpenCV EXR support.")
    print(f"Wrote {args.output} ({hdr.shape[1]}x{hdr.shape[0]})")


if __name__ == "__main__":
    main()
