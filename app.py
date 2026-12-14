"""Live elderly-recognition demo.

    python app.py                          # webcam 0
    python app.py --source clip.mp4 --save outputs/demo.mp4
    python app.py --network mobilenet      # faster detector

Press q to quit. cv2.imshow runs here (not in Jupyter) because it can hang inside notebooks on Windows.
"""
import argparse
import time

import cv2

from src import config as C
from src.pipeline import ElderlyPipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="webcam index or video/image path")
    ap.add_argument("--model", default=None, help="checkpoint; default = main model chosen in the notebook")
    ap.add_argument("--network", default="resnet50", choices=["resnet50", "mobilenet"])
    ap.add_argument("--save", default=None, help="write annotated video to this .mp4")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    pipe = ElderlyPipeline(args.model, args.network)
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src, int) else cv2.VideoCapture(src)
    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise SystemExit(f"cannot open source {args.source}")
    writer, fps, t_prev = None, 0.0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame, tracks = pipe(frame)
        now = time.time(); fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6) if fps else 1 / max(now - t_prev, 1e-6); t_prev = now
        n_old = sum(t["elderly"] for t in tracks)
        cv2.putText(frame, f"FPS {fps:4.1f} | faces {len(tracks)} | elderly {n_old}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        if args.save:
            if writer is None:
                h, w = frame.shape[:2]
                rate = cap.get(cv2.CAP_PROP_FPS) or 20
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), rate, (w, h))
            writer.write(frame)
        if not args.no_show:
            cv2.imshow("Elderly Recognition (q = quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
