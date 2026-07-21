"""
Example client: capture webcam frames and send them to the Mudra API,
printing the predicted mudra for each frame. Shows how a real-time consumer
would call the service.

    python client_example.py                       # localhost:8000, camera 0
    python client_example.py --url http://host:8000 --camera 1

Needs only: opencv-python, requests.  (Not part of the server image.)
"""

import argparse
import time
import cv2
import requests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--every", type=float, default=0.5,
                    help="seconds between requests")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")
    print(f"Sending frames to {args.url}/predict  (q to quit)")

    last = 0.0
    label = "..."
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()
        if now - last >= args.every:
            last = now
            ok, buf = cv2.imencode(".jpg", frame)
            try:
                r = requests.post(f"{args.url}/predict",
                                  files={"file": ("frame.jpg", buf.tobytes(),
                                                  "image/jpeg")},
                                  timeout=5)
                d = r.json()
                label = (f"{d['label']} {d['probability']*100:.0f}%"
                         if d.get("detected") else "no hand")
            except requests.RequestException as e:
                label = f"error: {e}"
            print(label)

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 0), -1)
        cv2.putText(frame, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 220, 0), 2, cv2.LINE_AA)
        cv2.imshow("Mudra API client (q to quit)", frame)
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
