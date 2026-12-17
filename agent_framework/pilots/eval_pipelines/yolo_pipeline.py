"""Optimizable Ultralytics inference on driver-selected, decoded BGR batches."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import torch
    from ultralytics import YOLO
    from ultralytics.engine.results import Results


def load_model(weights: str) -> YOLO:
    from ultralytics import YOLO

    return YOLO(weights)


def predict_batch(model: YOLO, images: list[np.ndarray], *, imgsz: int,
                  device: torch.device, half: bool) -> list[Results]:
    """Return one raw detection result per input image, in input order."""
    return model.predict(source=images, imgsz=imgsz, batch=len(images), device=device,
                         half=half, verbose=False, save=False, stream=False)
