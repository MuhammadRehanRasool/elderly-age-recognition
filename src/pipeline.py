"""Real-time multi-face pipeline (Algorithm 3): detect -> align -> CNN -> IoU tracking + EMA -> draw."""
import json

import cv2
import numpy as np
import torch

from . import config as C
from .data import gpu_preprocess
from .detector import FaceDetector, align_face
from .models import build_model, dex_outputs, predict_probs

THRESHOLD_JSON = C.OUTPUTS_DIR / "elderly_threshold.json"   # {"model", "tau"} written by the notebook (Algorithm 4)


class AgeEstimator:
    """Loads a trained checkpoint; maps aligned 200x200 RGB crops to 101-way age probabilities."""

    def __init__(self, ckpt=C.MODELS_DIR / "resnet50.pt", device="cuda", tta=True):
        state = torch.load(ckpt, map_location=device)
        self.model = build_model(state["arch"], pretrained=False).to(device).eval()
        self.model.load_state_dict(state["state_dict"])
        self.device, self.tta = device, tta

    @torch.no_grad()
    def __call__(self, crops):
        x = torch.from_numpy(np.stack(crops)).to(self.device)
        x = gpu_preprocess(x, train=False)              # identical to evaluation preprocessing
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
            return predict_probs(self.model, x, tta=self.tta).cpu()


def iou(a, b):
    x1, y1 = np.maximum(a[:2], b[:2]); x2, y2 = np.minimum(a[2:], b[2:])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


class Tracker:
    """Greedy IoU matching of faces across frames; per track the 101-way probabilities are smoothed by the
    first-order recurrence h_t = alpha*h_{t-1} + (1-alpha)*p_t (EMA). The elderly flag uses hysteresis
    (on at P(E) >= tau + m, off at P(E) < tau - m) so the label does not flicker around the threshold."""

    def __init__(self, tau=0.5, alpha=0.6, margin=0.05, iou_thr=0.3, max_missed=5):
        self.tau, self.alpha, self.margin, self.iou_thr, self.max_missed = tau, alpha, margin, iou_thr, max_missed
        self.tracks, self.next_id = [], 0

    def update(self, boxes, probs):
        for t in self.tracks:
            t["missed"] += 1
        free = list(range(len(self.tracks)))
        for box, p in zip(boxes, probs):
            scores = [iou(box, self.tracks[j]["box"]) for j in free]
            if scores and max(scores) >= self.iou_thr:
                t = self.tracks[free.pop(int(np.argmax(scores)))]
                t["h"] = self.alpha * t["h"] + (1 - self.alpha) * p
                t.update(box=box, missed=0)
            else:
                t = {"id": self.next_id, "box": box, "h": p.clone(), "missed": 0, "elderly": False}
                self.tracks.append(t); self.next_id += 1
            age, gp = dex_outputs(t["h"].unsqueeze(0))
            t["age"], t["group_p"] = float(age), gp[0]
            pe = float(gp[0, C.ELDERLY_IDX])
            t["elderly"] = pe >= self.tau - self.margin if t["elderly"] else pe >= self.tau + self.margin
        self.tracks = [t for t in self.tracks if t["missed"] <= self.max_missed]
        return [t for t in self.tracks if t["missed"] == 0]


def draw(frame, tracks):
    for t in tracks:
        x1, y1, x2, y2 = t["box"].astype(int)
        if t["elderly"]:
            color, label = (0, 0, 255), f"ELDERLY {100 * float(t['group_p'][C.ELDERLY_IDX]):.0f}%"
        else:
            g = int(t["group_p"][:C.ELDERLY_IDX].argmax())         # best non-elderly group
            color, label = (0, 200, 0), f"{C.GROUP_NAMES[g]} {100 * float(t['group_p'][g]):.0f}%"
        label += f" (~{t['age']:.0f}y)"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if t["elderly"] else 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


class ElderlyPipeline:
    """ckpt / tau default to the main model and the validation-tuned threshold saved by the notebook."""

    def __init__(self, ckpt=None, network="resnet50", tau=None, smooth=True):
        saved = json.loads(THRESHOLD_JSON.read_text()) if THRESHOLD_JSON.exists() else {}
        ckpt = ckpt or C.MODELS_DIR / f"{saved.get('model', 'resnet50')}.pt"
        tau = saved.get("tau", 0.5) if tau is None else tau
        self.detector, self.estimator = FaceDetector(network), AgeEstimator(ckpt)
        self.tracker = Tracker(tau=tau, alpha=0.6 if smooth else 0.0)

    def __call__(self, frame_bgr):
        """Annotate one BGR frame in place; returns (frame, active_tracks)."""
        faces = self.detector(frame_bgr)
        probs = self.estimator([align_face(frame_bgr, f["kps"]) for f in faces]) if faces else []
        tracks = self.tracker.update([f["box"] for f in faces], probs)
        return draw(frame_bgr, tracks), tracks
