"""
1. Select prompted emotion with keys 1-7.
2. Ask volunteer to make that face.
3. Press SPACE.
4. Script samples several frames, aggregates probabilities, sends one NICO mimic preset.
5. Trial data is appended to CSV.

Keys:
  0 neutral
  1 happiness
  2 sadness
  3 surprise
  4 fear
  5 disgust
  6 anger

  SPACE  capture trial
  n      send neutral/reset
  q      quit

Example Laptop camera run:
python nico_fer_live.py \
  --checkpoint checkpoints/best_loss_model.pth \
  --participant P001 \
  --camera 0 \
  --show \
  --dry-run \
  --out results/nico_fer_trials.csv \
  --save-images results/images \
  --samples-per-trial 15 \
  --sample-delay 0.05 \
  --min-confidence 0.25 \
  --face-margin 0.05 \
  --camera-zoom 400

Example with NICO:
python nico_fer_live.py \
  --checkpoint checkpoints/best_loss_model.pth \
  --participant P001 \
  --camera 1 \
  --show \
  --port /dev/ttyACM0 \
  --out results/nico_fer_trials.csv \
  --save-images results/images \
  --samples-per-trial 15 \
  --sample-delay 0.05 \
  --min-confidence 0.25 \
  --face-margin 0.05 \
  --camera-zoom 400

You may need to change the value of --camera to suit your environment.

"""

from __future__ import annotations
import subprocess
import argparse
import csv
import glob
import json
import os
import sys
import time
import cv2
import mediapipe as mp
import numpy as np
import serial
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter
from pathlib import Path
from typing import Optional
from facenet_pytorch.models.inception_resnet_v1 import InceptionResnetV1
from torchvision import transforms


def set_camera_controls(device_id: int, controls: dict[str, int]) -> None:
    for control, value in controls.items():
        command = [
            "v4l2-ctl",
            "-d",
            f"/dev/video{device_id}",
            "-c",
            f"{control}={value}",
        ]
        subprocess.check_output(command)


def set_camera_zoom(camera_source, zoom: int | None) -> None:
    if zoom is None:
        return

    if not isinstance(camera_source, int):
        print("[warning] --camera-zoom requires a numeric camera ID, e.g. --camera 0")
        return

    zoom = max(100, min(800, int(zoom)))

    try:
        set_camera_controls(camera_source, {"zoom_absolute": zoom})
        print(f"Set /dev/video{camera_source} zoom_absolute={zoom}")
    except Exception as e:
        print(f"[warning] Could not set camera zoom_absolute={zoom}: {e}")


def apply_digital_zoom(frame: np.ndarray, zoom: float = 1.0) -> np.ndarray:
    """
    Center-crop and resize frame back to original size.

    zoom=1.0 -> no zoom
    zoom=1.5 -> 1.5x digital zoom
    zoom=2.0 -> 2x digital zoom
    """
    if zoom <= 1.0:
        return frame

    h, w = frame.shape[:2]

    crop_w = int(w / zoom)
    crop_h = int(h / zoom)

    crop_w = max(1, min(crop_w, w))
    crop_h = max(1, min(crop_h, h))

    x1 = (w - crop_w) // 2
    y1 = (h - crop_h) // 2
    x2 = x1 + crop_w
    y2 = y1 + crop_h

    cropped = frame[y1:y2, x1:x2]
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)


NICO_PRESETS = {
    "neutral",
    "happiness",
    "sadness",
    "surprise",
    "fear",
    "disgust",
    "anger",
    "clear",
}

LABEL_TO_EMOTION = {
    0: "neutral",
    1: "happiness",
    2: "sadness",
    3: "surprise",
    4: "fear",
    5: "disgust",
    6: "anger",
}

EMOTION_TO_LABEL = {v: k for k, v in LABEL_TO_EMOTION.items()}

KEY_TO_PROMPT = {
    ord("0"): "neutral",
    ord("1"): "happiness",
    ord("2"): "sadness",
    ord("3"): "surprise",
    ord("4"): "fear",
    ord("5"): "disgust",
    ord("6"): "anger",
}


class REPHNS2Model(nn.Module):
    def __init__(
        self,
        num_classes: int,
        hidden_dim: int = 256,
        dropout: float = 0.5,
        backbone_pretrained: str | None = "vggface2",
    ):
        super().__init__()
        self.backbone = InceptionResnetV1(
            pretrained=backbone_pretrained,
            classify=False,
        )
        self.classifier = nn.Sequential(
            nn.Linear(512, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x)
        return self.classifier(feats)


def _safe_torch_load(path: str, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
    return checkpoint


def load_bc_replication_model(
    checkpoint_path: str,
    num_classes: int = 7,
    hidden_dim: int = 256,
    dropout: float = 0.5,
    device: torch.device | str | None = None,
    strict: bool = False,
) -> nn.Module:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    model = REPHNS2Model(
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        dropout=dropout,
        backbone_pretrained=None,
    ).to(device)

    checkpoint = _safe_torch_load(checkpoint_path, map_location="cpu")
    state = _extract_state_dict(checkpoint)

    if not isinstance(state, dict):
        raise TypeError(f"Checkpoint does not contain a valid state_dict: {checkpoint_path}")

    state = {k.replace("module.", ""): v for k, v in state.items()}

    missing, unexpected = model.load_state_dict(state, strict=strict)

    if missing:
        print("[warning] Missing checkpoint keys:")
        for key in missing[:20]:
            print(f"  {key}")
        if len(missing) > 20:
            print(f"  ... and {len(missing) - 20} more")

    if unexpected:
        print("[warning] Unexpected checkpoint keys:")
        for key in unexpected[:20]:
            print(f"  {key}")
        if len(unexpected) > 20:
            print(f"  ... and {len(unexpected) - 20} more")

    model.eval()
    return model


class NicoMimicController:
    def __init__(
        self,
        port: Optional[str] = None,
        baudrate: int = 9600,
        timeout: float = 1.0,
        startup_delay: float = 2.0,
        dry_run: bool = False,
        append_newline: bool = False,
    ):
        self.dry_run = dry_run
        self.port = port or self.auto_detect_port()
        self.append_newline = append_newline
        self.last_sent: Optional[str] = None
        self.ser = None

        if self.dry_run:
            print("[dry-run] Serial disabled. Presets will only be printed.")
            return

        if not self.port:
            raise RuntimeError(
                "No serial port specified and no likely Arduino/NICO port was auto-detected. "
                "Use --port /dev/ttyACM0 or --dry-run."
            )

        print(f"Opening serial port: {self.port}")
        self.ser = serial.Serial(self.port, baudrate, timeout=timeout)
        time.sleep(startup_delay)

    @staticmethod
    def list_candidate_ports() -> list[str]:
        patterns = [
            "/dev/serial/by-id/*",
            "/dev/ttyACM*",
            "/dev/ttyUSB*",
        ]

        ports: list[str] = []
        for pattern in patterns:
            ports.extend(p for p in glob.glob(pattern) if os.path.exists(p))

        seen = set()
        ordered = []
        for p in ports:
            if p not in seen:
                seen.add(p)
                ordered.append(p)

        return ordered

    @classmethod
    def auto_detect_port(cls) -> Optional[str]:
        ports = cls.list_candidate_ports()
        if not ports:
            return None

        for p in ports:
            if p.startswith("/dev/serial/by-id/"):
                return p
        for p in ports:
            if "/dev/ttyACM" in p:
                return p
        for p in ports:
            if "/dev/ttyUSB" in p:
                return p

        return ports[0]

    def send_preset(self, preset_name: str, force: bool = False):
        if preset_name not in NICO_PRESETS:
            raise ValueError(f"Invalid NICO preset: {preset_name}")

        if not force and preset_name == self.last_sent:
            return

        payload = preset_name + ("\n" if self.append_newline else "")

        if self.dry_run:
            print(f"[dry-run] Would send preset: {preset_name}")
        else:
            assert self.ser is not None
            self.ser.write(payload.encode("utf-8"))
            self.ser.flush()
            print(f"Sent preset: {preset_name}")

        self.last_sent = preset_name

    def close(self):
        if self.ser is not None and self.ser.is_open:
            self.ser.close()
            print("Serial connection closed.")


class EmotionRecognizer:
    def __init__(
        self,
        checkpoint_path: str,
        image_size: int = 224,
        device: Optional[str] = None,
        num_classes: int = 7,
        hidden_dim: int = 256,
        dropout: float = 0.5,
    ):
        self.image_size = image_size
        self.device = torch.device(device) if device else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = load_bc_replication_model(
            checkpoint_path=checkpoint_path,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            dropout=dropout,
            device=self.device,
            strict=False,
        )

        self.transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

        print(f"Loaded PyTorch FER checkpoint: {checkpoint_path}")
        print(f"Using device: {self.device}")
        print(f"Using input size: {self.image_size}x{self.image_size}")

    def preprocess_face(self, face_bgr: np.ndarray) -> torch.Tensor:
        if face_bgr.size == 0:
            raise ValueError("Empty face crop.")

        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        x = self.transform(face_rgb)
        return x.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict(self, face_bgr: np.ndarray):
        x = self.preprocess_face(face_bgr)
        logits = self.model(x)
        probs = F.softmax(logits, dim=1)[0]

        pred_idx = int(torch.argmax(probs).item())
        confidence = float(probs[pred_idx].item())
        emotion = LABEL_TO_EMOTION[pred_idx]

        return emotion, confidence, probs.detach().cpu().numpy()


def parse_camera_source(value: str):
    try:
        return int(value)
    except ValueError:
        return value


def expand_box(
    x: int,
    y: int,
    w: int,
    h: int,
    frame_w: int,
    frame_h: int,
    margin: float = 0.25,
):
    dx = int(w * margin)
    dy = int(h * margin)

    x1 = max(0, x - dx)
    y1 = max(0, y - dy)
    x2 = min(frame_w, x + w + dx)
    y2 = min(frame_h, y + h + dy)

    return x1, y1, x2, y2


def detect_largest_face(
    frame: np.ndarray,
    face_detector,
    min_face_size: int,
    face_margin: float,
    min_detection_confidence: float,
):
    frame_h, frame_w = frame.shape[:2]
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detector.process(frame_rgb)

    faces = []

    if results.detections:
        for detection in results.detections:
            score = float(detection.score[0])

            if score < min_detection_confidence:
                continue

            bbox = detection.location_data.relative_bounding_box

            x = int(bbox.xmin * frame_w)
            y = int(bbox.ymin * frame_h)
            w = int(bbox.width * frame_w)
            h = int(bbox.height * frame_h)

            x = max(0, x)
            y = max(0, y)
            w = min(frame_w - x, w)
            h = min(frame_h - y, h)

            if w < min_face_size or h < min_face_size:
                continue

            aspect = w / max(h, 1)
            if aspect < 0.65 or aspect > 1.45:
                continue

            faces.append((x, y, w, h, score))

    if not faces:
        return None, 0

    x, y, w, h, score = max(faces, key=lambda b: b[2] * b[3])
    x1, y1, x2, y2 = expand_box(
        x,
        y,
        w,
        h,
        frame_w,
        frame_h,
        margin=face_margin,
    )

    return {
        "bbox_raw": [int(x), int(y), int(w), int(h)],
        "bbox_expanded": [int(x1), int(y1), int(x2), int(y2)],
        "score": float(score),
    }, len(faces)


def draw_probs(frame: np.ndarray, probs: np.ndarray, x: int = 20, y: int = 105):
    for idx, p in enumerate(probs):
        emotion = LABEL_TO_EMOTION[idx]
        text = f"{idx} {emotion:10s}: {p:.2f}"
        cv2.putText(
            frame,
            text,
            (x, y + idx * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )


def draw_hud(
    frame: np.ndarray,
    current_prompt: str,
    trial_index: int,
    last_result_text: str,
    last_probs: Optional[np.ndarray],
    show_probs: bool,
):
    cv2.putText(
        frame,
        f"Prompt: {current_prompt} | Trial: {trial_index}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        "0 neutral 1 happiness 2 sadness 3 surprise 4 fear 5 disgust 6 anger | SPACE capture | n neutral | q quit",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 255, 0),
        1,
        cv2.LINE_AA,
    )

    if last_result_text:
        cv2.putText(
            frame,
            last_result_text,
            (20, frame.shape[0] - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    if show_probs and last_probs is not None:
        draw_probs(frame, last_probs)


def append_trial_row(csv_path: str, row: dict):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "timestamp",
        "participant_id",
        "trial_index",
        "prompted_emotion",
        "detected_emotion",
        "voted_emotion",
        "nico_preset_sent",
        "confidence",
        "mean_frame_confidence",
        "min_confidence_threshold",
        "accepted",
        "num_frames_requested",
        "num_frames_used",
        "num_frames_no_face",
        "num_faces_detected_total",
        "prob_neutral",
        "prob_happiness",
        "prob_sadness",
        "prob_surprise",
        "prob_fear",
        "prob_disgust",
        "prob_anger",
        "votes_json",
        "bbox_json",
        "face_detection_scores_json",
        "image_path",
        "face_crop_path",
        "checkpoint",
        "camera",
        "notes",
    ]

    write_header = not csv_path.exists()

    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if write_header:
            writer.writeheader()

        writer.writerow(row)


def save_trial_images(
    save_dir: Optional[str],
    participant: str,
    trial_index: int,
    frame: Optional[np.ndarray],
    face_crop: Optional[np.ndarray],
):
    if not save_dir or frame is None:
        return "", ""

    root = Path(save_dir) / participant
    root.mkdir(parents=True, exist_ok=True)

    frame_path = root / f"trial_{trial_index:04d}_frame.jpg"
    crop_path = root / f"trial_{trial_index:04d}_face.jpg"

    cv2.imwrite(str(frame_path), frame)

    if face_crop is not None and face_crop.size > 0:
        cv2.imwrite(str(crop_path), face_crop)
    else:
        crop_path = Path("")

    return str(frame_path), str(crop_path) if str(crop_path) else ""


def aggregate_trial_predictions(predictions: list[dict]):
    if not predictions:
        return None

    probs_stack = np.stack([p["probs"] for p in predictions], axis=0)
    mean_probs = probs_stack.mean(axis=0)

    pred_idx = int(np.argmax(mean_probs))
    detected_emotion = LABEL_TO_EMOTION[pred_idx]
    confidence = float(mean_probs[pred_idx])

    frame_votes = Counter(p["emotion"] for p in predictions)
    voted_emotion = frame_votes.most_common(1)[0][0]

    mean_frame_confidence = float(np.mean([p["confidence"] for p in predictions]))

    return {
        "detected_emotion": detected_emotion,
        "voted_emotion": voted_emotion,
        "confidence": confidence,
        "mean_frame_confidence": mean_frame_confidence,
        "mean_probs": mean_probs,
        "votes": dict(frame_votes),
    }


def run_trial(
    cap,
    recognizer: EmotionRecognizer,
    face_detector,
    prompted_emotion: str,
    samples_per_trial: int,
    sample_delay: float,
    min_face_size: int,
    face_margin: float,
    face_detection_confidence: float,
    digital_zoom: float = 1.0,
):
    predictions = []

    num_frames_no_face = 0
    num_faces_detected_total = 0

    last_frame = None
    last_face_crop = None
    last_bbox = None
    face_detection_scores = []

    for _ in range(samples_per_trial):
        ok, frame = cap.read()
        if not ok:
            break

        frame = apply_digital_zoom(frame, digital_zoom)

        last_frame = frame.copy()

        face_info, faces_count = detect_largest_face(
            frame=frame,
            face_detector=face_detector,
            min_face_size=min_face_size,
            face_margin=face_margin,
            min_detection_confidence=face_detection_confidence,
        )

        num_faces_detected_total += faces_count

        if face_info is None:
            num_frames_no_face += 1
            time.sleep(sample_delay)
            continue

        x1, y1, x2, y2 = face_info["bbox_expanded"]
        face_crop = frame[y1:y2, x1:x2]

        if face_crop.size == 0:
            num_frames_no_face += 1
            time.sleep(sample_delay)
            continue

        emotion, confidence, probs = recognizer.predict(face_crop)

        predictions.append(
            {
                "emotion": emotion,
                "confidence": confidence,
                "probs": probs,
                "bbox": face_info["bbox_expanded"],
                "face_score": face_info["score"],
            }
        )

        last_face_crop = face_crop.copy()
        last_bbox = face_info["bbox_expanded"]
        face_detection_scores.append(face_info["score"])

        time.sleep(sample_delay)

    aggregate = aggregate_trial_predictions(predictions)

    return {
        "prompted_emotion": prompted_emotion,
        "aggregate": aggregate,
        "predictions": predictions,
        "num_frames_requested": samples_per_trial,
        "num_frames_used": len(predictions),
        "num_frames_no_face": num_frames_no_face,
        "num_faces_detected_total": num_faces_detected_total,
        "last_frame": last_frame,
        "last_face_crop": last_face_crop,
        "last_bbox": last_bbox,
        "face_detection_scores": face_detection_scores,
    }


def build_argparser():
    p = argparse.ArgumentParser(
        description="Trial-based FER experiment for NICO."
    )

    p.add_argument(
        "--checkpoint",
        "--weights",
        dest="checkpoint",
        required=True,
        help="Path to trained PyTorch .pt/.pth checkpoint.",
    )

    p.add_argument("--participant", required=True, help="Participant ID, e.g. P001.")
    p.add_argument("--out", default="results/nico_fer_trials.csv", help="Output CSV path.")
    p.add_argument("--save-images", default=None, help="Optional directory for saved frames/crops.")
    p.add_argument("--notes", default="", help="Optional notes saved with every trial.")

    p.add_argument("--port", default=None, help="Serial port, e.g. /dev/ttyACM0.")
    p.add_argument("--baudrate", type=int, default=9600)
    p.add_argument("--serial-newline", action="store_true", help="Append newline after each serial command.")
    p.add_argument("--dry-run", action="store_true", help="Do not use serial; only print presets.")

    p.add_argument("--camera", default="0", help="Camera index or video path. Example: 0, 1, /dev/video2.")
    p.add_argument("--show", action="store_true", help="Show debug video window.")
    p.add_argument("--show-probs", action="store_true", help="Show class probabilities in debug window.")

    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--num-classes", type=int, default=7)
    p.add_argument("--device", default=None, help="Optional device override: cuda, cpu, cuda:0.")

    p.add_argument("--min-confidence", type=float, default=0.25)
    p.add_argument("--samples-per-trial", type=int, default=15)
    p.add_argument("--sample-delay", type=float, default=0.05)
    p.add_argument("--expression-hold-time", type=float, default=2.0)
    p.add_argument("--neutral-after-trial", action="store_true", help="Send neutral after expression hold time.")

    p.add_argument("--face-margin", type=float, default=0.05)
    p.add_argument("--min-face-size", type=int, default=80)
    p.add_argument("--face-detection-confidence", type=float, default=0.6)

    p.add_argument("--initial-prompt", default="neutral", choices=list(EMOTION_TO_LABEL.keys()))

    p.add_argument(
        "--camera-zoom",
        type=int,
        default=None,
        help="NICO hardware camera zoom_absolute value. Usually 100-800. 100 = widest.",
    )

    p.add_argument(
        "--digital-zoom",
        type=float,
        default=1.0,
        help="Digital center zoom. 1.0 disables zoom, 1.5 = 1.5x, 2.0 = 2x.",
    )

    return p


def main():
    args = build_argparser().parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Checkpoint not found: {checkpoint_path}", file=sys.stderr)
        return 1

    camera_source = parse_camera_source(args.camera)

    controller = None
    cap = None
    face_detector = None

    trial_index = 1
    current_prompt = args.initial_prompt
    last_result_text = ""
    last_probs = None

    try:
        controller = NicoMimicController(
            port=args.port,
            baudrate=args.baudrate,
            dry_run=args.dry_run,
            append_newline=args.serial_newline,
        )

        recognizer = EmotionRecognizer(
            checkpoint_path=str(checkpoint_path),
            image_size=args.image_size,
            device=args.device,
            num_classes=args.num_classes,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
        )

        mp_face_detection = mp.solutions.face_detection
        face_detector = mp_face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=args.face_detection_confidence,
        )

        cap = cv2.VideoCapture(camera_source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera/video source: {args.camera}")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_FPS, 30)
        set_camera_zoom(camera_source, args.camera_zoom)

        print("NICO FER experiment started.")
        print("Keys: 0 neutral | 1 happiness | 2 sadness | 3 surprise | 4 fear | 5 disgust | 6 anger")
        print("SPACE capture trial | n neutral/reset | q quit")

        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read frame.")
                break

            frame = apply_digital_zoom(frame, args.digital_zoom)

            face_info, _ = detect_largest_face(
                frame=frame,
                face_detector=face_detector,
                min_face_size=args.min_face_size,
                face_margin=args.face_margin,
                min_detection_confidence=args.face_detection_confidence,
            )

            if face_info is not None:
                x1, y1, x2, y2 = face_info["bbox_expanded"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            if args.show:
                draw_hud(
                    frame=frame,
                    current_prompt=current_prompt,
                    trial_index=trial_index,
                    last_result_text=last_result_text,
                    last_probs=last_probs,
                    show_probs=args.show_probs,
                )
                cv2.imshow("NICO FER experiment", frame)
                key = cv2.waitKey(1) & 0xFF
            else:
                key = cv2.waitKey(1) & 0xFF

            if key in KEY_TO_PROMPT:
                current_prompt = KEY_TO_PROMPT[key]

                controller.send_preset("clear", force=True)

                last_probs = None
                last_result_text = f"Selected prompt: {current_prompt} | NICO face cleared"

                print(last_result_text)

            elif key == ord("n"):
                controller.send_preset("neutral", force=True)
                last_result_text = "Sent neutral/reset"
                print(last_result_text)

            elif key == ord(" "):
                print(f"\nTrial {trial_index}: prompted={current_prompt}")

                trial = run_trial(
                    cap=cap,
                    recognizer=recognizer,
                    face_detector=face_detector,
                    prompted_emotion=current_prompt,
                    samples_per_trial=args.samples_per_trial,
                    sample_delay=args.sample_delay,
                    min_face_size=args.min_face_size,
                    face_margin=args.face_margin,
                    face_detection_confidence=args.face_detection_confidence,
                    digital_zoom=args.digital_zoom,
                )

                aggregate = trial["aggregate"]

                if aggregate is None:
                    detected_emotion = "no_face"
                    voted_emotion = ""
                    nico_preset_sent = "neutral"
                    confidence = 0.0
                    mean_frame_confidence = 0.0
                    mean_probs = np.zeros(args.num_classes, dtype=np.float32)
                    votes = {}

                    controller.send_preset("neutral")
                    last_result_text = "Trial failed: no valid face detected"
                    print(last_result_text)

                else:
                    detected_emotion = aggregate["detected_emotion"]
                    voted_emotion = aggregate["voted_emotion"]
                    confidence = aggregate["confidence"]
                    mean_frame_confidence = aggregate["mean_frame_confidence"]
                    mean_probs = aggregate["mean_probs"]
                    votes = aggregate["votes"]
                    last_probs = mean_probs

                    if confidence >= args.min_confidence:
                        nico_preset_sent = detected_emotion
                        controller.send_preset(nico_preset_sent)
                        accepted = True
                    else:
                        nico_preset_sent = "neutral"
                        controller.send_preset("neutral")
                        accepted = False

                    last_result_text = (
                        f"Trial {trial_index}: prompt={current_prompt}, "
                        f"detected={detected_emotion}, conf={confidence:.3f}, "
                        f"accepted={accepted}"
                    )
                    print(last_result_text)
                    print("Mean probs:", np.round(mean_probs, 3))
                    print("Votes:", votes)

                    if args.neutral_after_trial:
                        time.sleep(args.expression_hold_time)
                        controller.send_preset("neutral", force=True)

                image_path, face_crop_path = save_trial_images(
                    save_dir=args.save_images,
                    participant=args.participant,
                    trial_index=trial_index,
                    frame=trial["last_frame"],
                    face_crop=trial["last_face_crop"],
                )

                row = {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "participant_id": args.participant,
                    "trial_index": trial_index,
                    "prompted_emotion": current_prompt,
                    "detected_emotion": detected_emotion,
                    "voted_emotion": voted_emotion,
                    "nico_preset_sent": nico_preset_sent,
                    "confidence": float(confidence),
                    "mean_frame_confidence": float(mean_frame_confidence),
                    "min_confidence_threshold": float(args.min_confidence),
                    "accepted": int(confidence >= args.min_confidence),
                    "num_frames_requested": int(trial["num_frames_requested"]),
                    "num_frames_used": int(trial["num_frames_used"]),
                    "num_frames_no_face": int(trial["num_frames_no_face"]),
                    "num_faces_detected_total": int(trial["num_faces_detected_total"]),
                    "prob_neutral": float(mean_probs[0]),
                    "prob_happiness": float(mean_probs[1]),
                    "prob_sadness": float(mean_probs[2]),
                    "prob_surprise": float(mean_probs[3]),
                    "prob_fear": float(mean_probs[4]),
                    "prob_disgust": float(mean_probs[5]),
                    "prob_anger": float(mean_probs[6]),
                    "votes_json": json.dumps(votes),
                    "bbox_json": json.dumps(trial["last_bbox"]),
                    "face_detection_scores_json": json.dumps(trial["face_detection_scores"]),
                    "image_path": image_path,
                    "face_crop_path": face_crop_path,
                    "checkpoint": str(checkpoint_path),
                    "camera": str(args.camera),
                    "notes": args.notes,
                }

                append_trial_row(args.out, row)
                print(f"Saved trial {trial_index} to {args.out}")

                trial_index += 1

            elif key == ord("q"):
                break

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        return 130

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    finally:
        if cap is not None:
            cap.release()

        if face_detector is not None:
            face_detector.close()

        if args.show:
            cv2.destroyAllWindows()

        if controller is not None:
            try:
                controller.send_preset("clear", force=True)
            except Exception:
                pass
            controller.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())