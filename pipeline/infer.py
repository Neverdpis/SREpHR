"""Simple FER inference on images, folders, or a live camera.

Examples:
  python infer.py image --checkpoint checkpoints/best_model.pth --input examples/happy.jpg
  python infer.py folder --checkpoint checkpoints/best_model.pth --input examples --out predictions.csv
  python infer.py camera --checkpoint checkpoints/best_model.pth --camera 0 --show
  python infer.py camera --checkpoint checkpoints/best_model.pth --camera 0 --show --port /dev/ttyACM0
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from model import load_model

try:
    import mediapipe as mp
except Exception:
    mp = None

try:
    import serial
except Exception:
    serial = None

LABELS = {
    0: "neutral",
    1: "happiness",
    2: "sadness",
    3: "surprise",
    4: "fear",
    5: "disgust",
    6: "anger",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_camera(value: str):
    try:
        return int(value)
    except ValueError:
        return value


def build_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class Predictor:
    def __init__(self, checkpoint: str, image_size: int, hidden_dim: int, dropout: float, device: Optional[str]):
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_model(
            checkpoint_path=checkpoint,
            num_classes=7,
            hidden_dim=hidden_dim,
            dropout=dropout,
            device=self.device,
            strict=False,
        )
        self.transform = build_transform(image_size)

    @torch.no_grad()
    def predict_pil(self, image: Image.Image):
        image = image.convert("RGB")
        x = self.transform(image).unsqueeze(0).to(self.device)
        logits = self.model(x)
        probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy()
        pred = int(np.argmax(probs))
        return LABELS[pred], float(probs[pred]), probs

    def predict_bgr(self, image_bgr: np.ndarray):
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        return self.predict_pil(Image.fromarray(rgb))


def detect_face_bgr(frame: np.ndarray, detector=None, margin: float = 0.15):
    h, w = frame.shape[:2]

    if detector is not None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = detector.process(rgb)
        if result.detections:
            best = max(result.detections, key=lambda d: d.location_data.relative_bounding_box.width * d.location_data.relative_bounding_box.height)
            box = best.location_data.relative_bounding_box
            x = int(box.xmin * w)
            y = int(box.ymin * h)
            bw = int(box.width * w)
            bh = int(box.height * h)
            return expand_and_crop(frame, x, y, bw, bh, margin)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None, None
    x, y, bw, bh = max(faces, key=lambda b: b[2] * b[3])
    return expand_and_crop(frame, x, y, bw, bh, margin)


def expand_and_crop(frame: np.ndarray, x: int, y: int, bw: int, bh: int, margin: float):
    h, w = frame.shape[:2]
    dx = int(bw * margin)
    dy = int(bh * margin)
    x1 = max(0, x - dx)
    y1 = max(0, y - dy)
    x2 = min(w, x + bw + dx)
    y2 = min(h, y + bh + dy)
    crop = frame[y1:y2, x1:x2]
    return crop, (x1, y1, x2, y2)


def open_serial(port: Optional[str], baudrate: int):
    if not port:
        return None
    if serial is None:
        raise RuntimeError("pyserial is not installed. Install it or remove --port.")
    ser = serial.Serial(port, baudrate, timeout=1.0)
    time.sleep(2.0)
    return ser


def send_if_changed(ser, command: str, last_command: Optional[str], append_newline: bool):
    if ser is None or command == last_command:
        return last_command
    payload = command + ("\n" if append_newline else "")
    ser.write(payload.encode("utf-8"))
    ser.flush()
    return command


def print_prediction(path: str, emotion: str, confidence: float, probs: np.ndarray):
    probs_text = ", ".join(f"{LABELS[i]}={p:.3f}" for i, p in enumerate(probs))
    print(f"{path}: {emotion} ({confidence:.3f}) | {probs_text}")


def run_image(args):
    predictor = Predictor(args.checkpoint, args.image_size, args.hidden_dim, args.dropout, args.device)
    image = Image.open(args.input)
    emotion, confidence, probs = predictor.predict_pil(image)
    print_prediction(args.input, emotion, confidence, probs)


def iter_images(root: str):
    path = Path(root)
    if path.is_file():
        yield path
        return
    for p in sorted(path.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p


def run_folder(args):
    predictor = Predictor(args.checkpoint, args.image_size, args.hidden_dim, args.dropout, args.device)
    rows = []
    for path in iter_images(args.input):
        try:
            emotion, confidence, probs = predictor.predict_pil(Image.open(path))
            print_prediction(str(path), emotion, confidence, probs)
            row = {"path": str(path), "prediction": emotion, "confidence": confidence}
            row.update({f"prob_{LABELS[i]}": float(p) for i, p in enumerate(probs)})
            rows.append(row)
        except Exception as exc:
            print(f"[warning] Failed {path}: {exc}")

    if args.out and rows:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved predictions to: {out}")


def run_camera(args):
    predictor = Predictor(args.checkpoint, args.image_size, args.hidden_dim, args.dropout, args.device)
    cap = cv2.VideoCapture(parse_camera(args.camera))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera/video source: {args.camera}")

    detector = None
    if not args.no_face_detection and mp is not None:
        detector = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=args.face_detection_confidence)
    elif not args.no_face_detection:
        print("[warning] mediapipe not available; using OpenCV Haar face detector fallback.")

    ser = open_serial(args.port, args.baudrate)
    last_serial = None
    last_print_time = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            bbox = None
            crop = frame
            if not args.no_face_detection:
                detected_crop, bbox = detect_face_bgr(frame, detector=detector, margin=args.face_margin)
                if detected_crop is not None:
                    crop = detected_crop

            emotion, confidence, probs = predictor.predict_bgr(crop)

            if confidence >= args.min_confidence:
                last_serial = send_if_changed(ser, emotion, last_serial, args.serial_newline)

            now = time.time()
            if now - last_print_time >= args.print_every:
                print_prediction("camera", emotion, confidence, probs)
                last_print_time = now

            if args.show:
                if bbox is not None:
                    x1, y1, x2, y2 = bbox
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                text = f"{emotion} {confidence:.2f}"
                cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                cv2.imshow("FER camera", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in {ord("q"), 27}:
                    break
            else:
                if cv2.waitKey(1) & 0xFF in {ord("q"), 27}:
                    break
    finally:
        if ser is not None:
            try:
                send_if_changed(ser, "clear", None, args.serial_newline)
            finally:
                ser.close()
        if detector is not None:
            detector.close()
        cap.release()
        if args.show:
            cv2.destroyAllWindows()


def add_common_model_args(p):
    p.add_argument("--checkpoint", required=True, help="Path to best_model.pth or best_loss_model.pth.")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--device", default=None, help="Optional: cpu, cuda, cuda:0.")


def build_argparser():
    parser = argparse.ArgumentParser(description="Run the trained FER model")
    sub = parser.add_subparsers(dest="mode", required=True)
    p_img = sub.add_parser("image")
    add_common_model_args(p_img)
    p_img.add_argument("--input", required=True)
    p_img.set_defaults(func=run_image)
    p_folder = sub.add_parser("folder")
    add_common_model_args(p_folder)
    p_folder.add_argument("--input", required=True)
    p_folder.add_argument("--out", default="predictions.csv")
    p_folder.set_defaults(func=run_folder)
    p_cam = sub.add_parser("camera")
    add_common_model_args(p_cam)
    p_cam.add_argument("--camera", default="0")
    p_cam.add_argument("--show", action="store_true")
    p_cam.add_argument("--no-face-detection", action="store_true")
    p_cam.add_argument("--face-margin", type=float, default=0.15)
    p_cam.add_argument("--face-detection-confidence", type=float, default=0.6)
    p_cam.add_argument("--min-confidence", type=float, default=0.25)
    p_cam.add_argument("--print-every", type=float, default=1.0)
    p_cam.add_argument("--port", default=None)
    p_cam.add_argument("--baudrate", type=int, default=9600)
    p_cam.add_argument("--serial-newline", action="store_true")
    p_cam.set_defaults(func=run_camera)

    return parser


def main():
    args = build_argparser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
