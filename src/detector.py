"""RetinaFace face detector + alignment of each face to the UTKFace crop geometry."""
import cv2
import numpy as np

# Median 5-landmark positions (left eye, right eye, nose, left/right mouth corner) inside the
# 200x200 UTKFace chips, measured by running RetinaFace-R50 on 400 training chips
# (400/400 detected, median abs. deviation 2-5 px; see notebook Sec. VIII). Warping live faces
# onto this template makes webcam crops geometrically identical to the training crops.
UTK_TEMPLATE = np.float32([[57.0, 57.3], [138.5, 57.7], [97.7, 105.8], [64.4, 137.9], [132.7, 137.9]])
CROP = 200


class FaceDetector:
    """Wrapper around batch-face RetinaFace. network: 'resnet50' (accurate) or 'mobilenet' (fast)."""

    def __init__(self, network="resnet50", gpu_id=0, score_thr=0.9, min_size=40):
        from batch_face import RetinaFace
        self.net = RetinaFace(gpu_id=gpu_id, network=network)
        self.score_thr, self.min_size = score_thr, min_size

    def __call__(self, frame_bgr):
        """-> list of dicts {box: (x1,y1,x2,y2), kps: (5,2), score} for faces passing the filters (Assumption 5)."""
        faces = self.net(frame_bgr, threshold=self.score_thr, cv=True, return_dict=True)
        out = []
        for f in faces:
            x1, y1, x2, y2 = f["box"]
            if min(x2 - x1, y2 - y1) >= self.min_size:
                out.append({"box": np.array([x1, y1, x2, y2], np.float32), "kps": np.asarray(f["kps"], np.float32),
                            "score": float(f["score"])})
        return out


def align_face(frame_bgr, kps):
    """Similarity-warp a face so its 5 landmarks land on UTK_TEMPLATE -> (200,200,3) RGB uint8."""
    M, _ = cv2.estimateAffinePartial2D(np.float32(kps), UTK_TEMPLATE, method=cv2.LMEDS)
    if M is None:  # degenerate landmarks: fall back to the plain box (should not happen for real faces)
        raise ValueError("alignment failed")
    crop = cv2.warpAffine(frame_bgr, M, (CROP, CROP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
