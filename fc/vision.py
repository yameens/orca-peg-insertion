"""ZED-based ground truth for the insertion task (no robot-camera calibration needed).

The camera is FIXED. Two image regions (ROIs) are defined once with scripts/vision_setup.py:
    pick : around the weight at its pick spot
    hole : around hole 1 of the green block
For each ROI, two reference crops are stored: 'full' (weight there) and 'empty' (weight not there).
classify() compares the live crop with both references and returns which one it looks more like.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

WS = Path(__file__).resolve().parents[1]
VCFG = WS / "config" / "vision.yaml"
REFS = WS / "config" / "vision_refs"


class Zed:
    def __init__(self, serial: int | None = None, resolution: str = "HD1080"):
        import pyzed.sl as sl
        self.sl = sl
        self.cam = sl.Camera()
        ip = sl.InitParameters()
        ip.camera_resolution = getattr(sl.RESOLUTION, resolution)
        ip.depth_mode = sl.DEPTH_MODE.NONE
        if serial:
            ip.set_from_serial_number(int(serial))
        e = self.cam.open(ip)
        if e != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"ZED open failed: {e} (another program using it? USB 3?)")
        self.mat = sl.Mat()
        for _ in range(5):
            self.cam.grab()

    def grab(self) -> np.ndarray:
        for _ in range(3):                               # flush a couple of frames -> current image
            self.cam.grab()
        self.cam.retrieve_image(self.mat, self.sl.VIEW.LEFT)
        return self.mat.get_data()[:, :, :3].copy()

    def close(self):
        self.cam.close()


def crop(img: np.ndarray, roi) -> np.ndarray:
    x, y, w, h = [int(v) for v in roi]
    return img[y:y + h, x:x + w]


def _feat(c: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(c, cv2.COLOR_BGR2LAB).astype(np.float32)
    g = cv2.GaussianBlur(g, (7, 7), 0)
    g -= g.reshape(-1, 3).mean(0)                        # remove global brightness shifts
    return g


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(_feat(a) - _feat(b))))


class Verifier:
    def __init__(self, zed: Zed, out_dir: str | None = None):
        if not VCFG.exists():
            raise RuntimeError("no config/vision.yaml: run scripts/vision_setup.py first")
        self.zed = zed
        self.cfg = yaml.safe_load(open(VCFG))
        self.refs = {(r, s): cv2.imread(str(REFS / f"{r}_{s}.png"))
                     for r in self.cfg["rois"] for s in ("full", "empty")}
        self.out_dir = out_dir

    def classify(self, roi: str, img: np.ndarray | None = None, tag: str = "") -> dict:
        img = self.zed.grab() if img is None else img
        c = crop(img, self.cfg["rois"][roi])
        d_full, d_empty = _dist(c, self.refs[(roi, "full")]), _dist(c, self.refs[(roi, "empty")])
        state = "full" if d_full < d_empty else "empty"
        conf = abs(d_empty - d_full) / max(d_empty + d_full, 1e-6)
        res = {"roi": roi, "state": state, "confidence": round(conf, 3),
               "d_full": round(d_full, 2), "d_empty": round(d_empty, 2),
               "certain": conf >= self.cfg.get("min_confidence", 0.15)}
        if self.out_dir and tag:
            self.save(img, f"{tag}.png", {roi: res})
        return res

    def save(self, img, name, results: dict):
        vis = img.copy()
        for roi, res in results.items():
            x, y, w, h = [int(v) for v in self.cfg["rois"][roi]]
            col = (0, 200, 0) if res["state"] == "full" else (0, 0, 255)
            cv2.rectangle(vis, (x, y), (x + w, y + h), col, 3)
            cv2.putText(vis, f"{roi}: {res['state']} ({res['confidence']:.2f})", (x, max(25, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
        os.makedirs(self.out_dir, exist_ok=True)
        cv2.imwrite(os.path.join(self.out_dir, name), cv2.resize(vis, (vis.shape[1] // 2, vis.shape[0] // 2)))
