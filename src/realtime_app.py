"""Real-time ASL recognition with MediaPipe hand tracking, clean crops, and TFLite."""

import argparse
import gc
import sys
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

# Ensure project root is on sys.path whether executed as `python src/realtime_app.py` or `python -m src.realtime_app`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

from src import config
from src.dataset import get_preprocess_fn, load_class_names

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
PIP_SIZE = 110
RECOGNITION_MODES: tuple[str, ...] = ("ALL", "LETTERS", "NUMBERS")


def ensure_tflite_model(
    keras_model_path: Path = config.BEST_MODEL_PATH,
    tflite_model_path: Path = config.TFLITE_MODEL_PATH,
) -> Path:
    """Convert the trained Keras model to a dynamic-range quantized TFLite model if missing."""
    if tflite_model_path.exists():
        return tflite_model_path

    if not keras_model_path.exists():
        raise FileNotFoundError(
            f"Trained Keras model not found at {keras_model_path}. Run `python src/train.py` first."
        )

    print(f"[INFO] Converting {keras_model_path} to TFLite (Optimize.DEFAULT)...")
    model = tf.keras.models.load_model(keras_model_path)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_bytes = converter.convert()

    tflite_model_path.parent.mkdir(parents=True, exist_ok=True)
    tflite_model_path.write_bytes(tflite_bytes)
    print(f"[INFO] Saved TFLite model to: {tflite_model_path} ({len(tflite_bytes) / 1e6:.2f} MB)")

    del model, converter, tflite_bytes
    tf.keras.backend.clear_session()
    gc.collect()
    return tflite_model_path


def ensure_hand_landmarker_model(
    model_path: Path = config.HAND_LANDMARKER_PATH,
) -> Path:
    """Download MediaPipe hand_landmarker.task into models/ if not already present."""
    if model_path.exists():
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Downloading MediaPipe hand landmarker model to {model_path}...")
    urllib.request.urlretrieve(HAND_LANDMARKER_URL, str(model_path))
    print("[INFO] Downloaded hand_landmarker.task successfully.")
    return model_path


class _HandTracker:
    """Version-resilient MediaPipe hand tracker supporting both mp.solutions and Tasks API."""

    def __init__(self) -> None:
        self._use_solutions = hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")
        self._last_timestamp_ms = 0

        if self._use_solutions:
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=0.6,
                min_tracking_confidence=0.5,
            )
            self.connections = [
                (int(c[0]), int(c[1])) for c in mp.solutions.hands.HAND_CONNECTIONS
            ]
        else:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            task_path = ensure_hand_landmarker_model(config.HAND_LANDMARKER_PATH)
            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(task_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.6,
                min_hand_presence_confidence=0.6,
                min_tracking_confidence=0.5,
            )
            self._hands = vision.HandLandmarker.create_from_options(options)
            self.connections = [
                (int(c.start), int(c.end))
                for c in vision.HandLandmarksConnections.HAND_CONNECTIONS
            ]

    def detect(self, rgb_frame: np.ndarray):
        """Detect up to 1 hand in an unflipped RGB frame and return its 21 normalized landmarks."""
        if self._use_solutions:
            result = self._hands.process(rgb_frame)
            if result.multi_hand_landmarks:
                return result.multi_hand_landmarks[0].landmark
            return None

        now_ms = int(time.perf_counter() * 1000)
        timestamp_ms = max(self._last_timestamp_ms + 1, now_ms)
        self._last_timestamp_ms = timestamp_ms

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._hands.detect_for_video(mp_image, timestamp_ms)
        if result.hand_landmarks:
            return result.hand_landmarks[0]
        return None

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        self._hands.close()


def _create_tflite_interpreter(
    tflite_model_path: Path = config.TFLITE_MODEL_PATH,
    num_threads: int = config.TFLITE_NUM_THREADS,
) -> tuple[tf.lite.Interpreter, int, int]:
    """Load the TFLite interpreter with multi-threaded CPU execution."""
    interpreter = tf.lite.Interpreter(
        model_path=str(tflite_model_path),
        num_threads=num_threads,
    )
    interpreter.allocate_tensors()
    input_index = int(interpreter.get_input_details()[0]["index"])
    output_index = int(interpreter.get_output_details()[0]["index"])
    return interpreter, input_index, output_index


def _compute_hand_square_bbox(
    landmarks,
    frame_width: int,
    frame_height: int,
    padding_ratio: float = config.HAND_PADDING_RATIO,
) -> tuple[int, int, int, int]:
    """Compute a clamped square bounding box with padding around 21 hand landmarks."""
    xs = [int(lm.x * frame_width) for lm in landmarks]
    ys = [int(lm.y * frame_height) for lm in landmarks]

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    cx = (x_min + x_max) // 2
    cy = (y_min + y_max) // 2
    base_size = max(1, max(x_max - x_min, y_max - y_min))
    side = min(
        max(1, int(base_size * (1.0 + 2.0 * padding_ratio))),
        frame_width,
        frame_height,
    )
    half = side // 2

    x1 = max(0, min(cx - half, frame_width - side))
    y1 = max(0, min(cy - half, frame_height - side))
    return x1, y1, x1 + side, y1 + side


def _preprocess_224_rgb(roi_224_rgb: np.ndarray, preprocess_fn) -> np.ndarray:
    """Apply backbone preprocessing to a clean 224x224 RGB crop in [0, 255].

    Note: The trained MobileNetV2 model has no internal Rescaling layer, so
    `mobilenet_v2.preprocess_input` scales [0, 255] -> [-1.0, 1.0] exactly
    matching `src/dataset.py`. Never divide by 255.0 beforehand.
    """
    batch = np.expand_dims(roi_224_rgb.astype(np.float32), axis=0)
    return np.ascontiguousarray(preprocess_fn(batch), dtype=np.float32)


def _draw_hand_overlay(
    display_frame: np.ndarray,
    landmarks,
    connections: list[tuple[int, int]],
    raw_bbox: tuple[int, int, int, int],
    box_color: tuple[int, int, int],
) -> None:
    """Draw mirrored bounding box and 21 hand skeleton landmarks on the flipped display frame."""
    height, width = display_frame.shape[:2]
    x1, y1, x2, y2 = raw_bbox

    # Mirror bounding box coordinates horizontally to align with cv2.flip(clean_frame, 1)
    disp_x1 = max(0, width - x2)
    disp_x2 = min(width - 1, width - x1)
    cv2.rectangle(display_frame, (disp_x1, y1), (disp_x2, y2), box_color, 2)

    points: list[tuple[int, int]] = [
        (
            max(0, min(width - 1, int((1.0 - lm.x) * width))),
            max(0, min(height - 1, int(lm.y * height))),
        )
        for lm in landmarks
    ]

    for start_idx, end_idx in connections:
        cv2.line(display_frame, points[start_idx], points[end_idx], (230, 230, 230), 2, cv2.LINE_AA)

    for px, py in points:
        cv2.circle(display_frame, (px, py), 4, (0, 255, 120), -1, cv2.LINE_AA)
        cv2.circle(display_frame, (px, py), 4, (20, 20, 20), 1, cv2.LINE_AA)


def _draw_model_input_pip(
    display_frame: np.ndarray,
    model_input_224_rgb: np.ndarray | None,
    pip_size: int = PIP_SIZE,
) -> None:
    """Draw a Picture-in-Picture preview of the clean 224x224 crop in the top-right corner."""
    height, width = display_frame.shape[:2]
    margin = 14
    header_h = 22
    if width < pip_size + margin * 2 or height < pip_size + header_h + 100:
        return

    px2 = width - margin
    px1 = px2 - pip_size
    py1 = margin + header_h
    py2 = py1 + pip_size

    # Background & label frame
    cv2.rectangle(
        display_frame,
        (px1 - 3, py1 - header_h),
        (px2 + 3, py2 + 3),
        (20, 20, 20),
        -1,
    )
    cv2.putText(
        display_frame,
        "Model Input",
        (px1 + 6, py1 - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    if model_input_224_rgb is not None:
        pip_rgb = cv2.resize(model_input_224_rgb, (pip_size, pip_size), interpolation=cv2.INTER_AREA)
        display_frame[py1:py2, px1:px2] = cv2.cvtColor(pip_rgb, cv2.COLOR_RGB2BGR)
        border_color = (0, 220, 100)
    else:
        display_frame[py1:py2, px1:px2] = (38, 38, 38)
        cv2.putText(
            display_frame,
            "No Hand",
            (px1 + 18, py1 + pip_size // 2 + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (150, 150, 150),
            1,
            cv2.LINE_AA,
        )
        border_color = (90, 90, 90)

    cv2.rectangle(display_frame, (px1 - 1, py1 - 1), (px2, py2), border_color, 2)


def _apply_mode_filter(
    probs: np.ndarray,
    class_names: list[str],
    mode: str,
) -> np.ndarray:
    """Filter and re-normalize raw probabilities according to the active recognition mode."""
    if mode == "ALL":
        return probs

    filtered = probs.copy()
    if mode == "LETTERS":
        mask = np.array([not name.isdigit() for name in class_names], dtype=bool)
    elif mode == "NUMBERS":
        mask = np.array([name.isdigit() for name in class_names], dtype=bool)
    else:
        return probs

    filtered[~mask] = 0.0
    remaining_sum = float(filtered.sum())
    if remaining_sum > 0.0:
        filtered /= remaining_sum
    return filtered


def _draw_hud(
    display_frame: np.ndarray,
    hand_detected: bool,
    pred_label: str,
    confidence: float,
    fps: float,
    sentence: str,
    mode: str = "ALL",
) -> None:
    """Draw top-left prediction HUD and bottom interactive sentence bar."""
    height, width = display_frame.shape[:2]
    if not hand_detected:
        status_color = (0, 140, 255)
        sign_text = "No Hand Detected"
        conf_text = "Confidence: --"
    elif pred_label == "-":
        status_color = (0, 180, 255)
        sign_text = "Sign: ..."
        conf_text = "Confidence: --"
    elif confidence >= config.CONFIDENCE_THRESHOLD:
        status_color = (0, 220, 100)
        sign_text = f"Sign: {pred_label.upper()}"
        conf_text = f"Confidence: {confidence * 100:.1f}%"
    else:
        status_color = (0, 180, 255)
        sign_text = f"Sign: {pred_label.upper()}"
        conf_text = f"Confidence: {confidence * 100:.1f}%"

    # Top-left HUD panel
    cv2.rectangle(display_frame, (14, 14), (360, 154), (20, 20, 20), -1)
    cv2.rectangle(display_frame, (14, 14), (360, 154), status_color, 2)

    cv2.putText(
        display_frame,
        sign_text,
        (28, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95 if hand_detected else 0.80,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        display_frame,
        conf_text,
        (28, 84),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        status_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        display_frame,
        f"FPS: {fps:.1f}",
        (28, 112),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        display_frame,
        f"Mode: {mode}",
        (28, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 215, 90),
        2,
        cv2.LINE_AA,
    )

    # Bottom sentence bar & controls
    bar_top = max(0, height - 82)
    cv2.rectangle(display_frame, (0, bar_top), (width, height), (20, 20, 20), -1)
    display_sentence = sentence[-48:] if len(sentence) > 48 else sentence
    cv2.putText(
        display_frame,
        f"Text: {display_sentence}_",
        (18, bar_top + 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        display_frame,
        "[C] Append  [Space] Space  [B/Backspace] Del  [M] Mode  [R] Clear  [Q] Quit",
        (18, height - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )


def _open_camera(camera_index: int) -> cv2.VideoCapture:
    """Open webcam using DirectShow on Windows for fast startup and minimal buffer lag."""
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}.")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _inference_worker(
    interpreter: tf.lite.Interpreter,
    input_index: int,
    output_index: int,
    preprocess_fn,
    class_names: list[str],
    shared_state: dict[str, object],
    lock: threading.Lock,
    new_frame_event: threading.Event,
    stop_event: threading.Event,
) -> None:
    """Background daemon worker running TFLite classification on clean 224x224 RGB crops."""
    prob_buffer: deque[np.ndarray] = deque(maxlen=config.SMOOTHING_WINDOW)

    while not stop_event.is_set():
        if not new_frame_event.wait(timeout=0.05):
            continue

        with lock:
            hand_present = bool(shared_state["hand_present"])
            roi_224_rgb = shared_state["latest_roi_224"]
            mode = str(shared_state["mode"])
            if shared_state["reset_buffer"]:
                prob_buffer.clear()
                shared_state["reset_buffer"] = False
            shared_state["latest_roi_224"] = None
            new_frame_event.clear()

        if not hand_present:
            prob_buffer.clear()
            continue

        if roi_224_rgb is None:
            continue

        batch = _preprocess_224_rgb(roi_224_rgb, preprocess_fn)
        interpreter.set_tensor(input_index, batch)
        interpreter.invoke()
        raw_probs = interpreter.get_tensor(output_index)[0].copy()
        probs = _apply_mode_filter(raw_probs, class_names, mode)

        prob_buffer.append(probs)
        smoothed_probs = np.mean(prob_buffer, axis=0)
        pred_idx = int(np.argmax(smoothed_probs))
        pred_label = class_names[pred_idx]
        confidence = float(smoothed_probs[pred_idx])

        with lock:
            if (
                shared_state["hand_present"]
                and not shared_state["reset_buffer"]
                and shared_state["mode"] == mode
            ):
                shared_state["pred_label"] = pred_label
                shared_state["confidence"] = confidence


def run_realtime(
    camera_index: int = 0,
    backbone: str = config.BACKBONE,
    num_threads: int = config.TFLITE_NUM_THREADS,
) -> None:
    """Start live webcam capture with MediaPipe hand tracking and TFLite ASL classification."""
    if not config.CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"Class names file not found at {config.CLASS_NAMES_PATH}. Run `python src/train.py` first."
        )

    tflite_path = ensure_tflite_model(
        keras_model_path=config.BEST_MODEL_PATH,
        tflite_model_path=config.TFLITE_MODEL_PATH,
    )
    print(f"[INFO] Loading TFLite model from: {tflite_path} (threads={num_threads})")
    interpreter, input_index, output_index = _create_tflite_interpreter(
        tflite_model_path=tflite_path,
        num_threads=num_threads,
    )
    class_names = load_class_names(config.CLASS_NAMES_PATH)
    preprocess_fn = get_preprocess_fn(backbone)

    print("[INFO] Initializing MediaPipe Hand Tracker...")
    hand_tracker = _HandTracker()
    cap = _open_camera(camera_index)

    lock = threading.Lock()
    new_frame_event = threading.Event()
    stop_event = threading.Event()
    shared_state: dict[str, object] = {
        "hand_present": False,
        "latest_roi_224": None,
        "pred_label": "No Hand Detected",
        "confidence": 0.0,
        "mode": RECOGNITION_MODES[0],
        "reset_buffer": False,
    }

    worker = threading.Thread(
        target=_inference_worker,
        args=(
            interpreter,
            input_index,
            output_index,
            preprocess_fn,
            class_names,
            shared_state,
            lock,
            new_frame_event,
            stop_event,
        ),
        daemon=True,
    )
    worker.start()

    sentence = ""
    mode = RECOGNITION_MODES[0]
    prev_time = time.perf_counter()
    fps = 0.0

    print("[INFO] Webcam started. Press 'c' append, 'space' space, 'b'/Backspace del, 'm' mode, 'r' clear, 'q' quit.")
    try:
        while True:
            ret, raw_frame = cap.read()
            if not ret:
                print("[WARN] Failed to grab frame from webcam.")
                break

            # Preserve an untouched, unflipped copy for MediaPipe & clean hand cropping
            clean_frame = raw_frame.copy()
            frame_height, frame_width = clean_frame.shape[:2]
            clean_rgb = cv2.cvtColor(clean_frame, cv2.COLOR_BGR2RGB)

            landmarks = hand_tracker.detect(clean_rgb)
            display_frame = cv2.flip(clean_frame, 1)

            if landmarks is not None:
                raw_bbox = _compute_hand_square_bbox(
                    landmarks=landmarks,
                    frame_width=frame_width,
                    frame_height=frame_height,
                    padding_ratio=config.HAND_PADDING_RATIO,
                )
                x1, y1, x2, y2 = raw_bbox
                clean_crop_rgb = clean_rgb[y1:y2, x1:x2]
                roi_224_rgb = cv2.resize(
                    clean_crop_rgb,
                    config.IMAGE_SIZE,
                    interpolation=cv2.INTER_LINEAR,
                )

                with lock:
                    shared_state["hand_present"] = True
                    shared_state["latest_roi_224"] = roi_224_rgb.copy()
                    pred_label = str(shared_state["pred_label"])
                    confidence = float(shared_state["confidence"])
                new_frame_event.set()

                box_color = (
                    (0, 220, 100)
                    if confidence >= config.CONFIDENCE_THRESHOLD
                    else (0, 200, 255)
                )
                _draw_hand_overlay(
                    display_frame=display_frame,
                    landmarks=landmarks,
                    connections=hand_tracker.connections,
                    raw_bbox=raw_bbox,
                    box_color=box_color,
                )
                _draw_model_input_pip(display_frame, roi_224_rgb)
                hand_detected = True
            else:
                with lock:
                    shared_state["hand_present"] = False
                    shared_state["latest_roi_224"] = None
                    shared_state["pred_label"] = "No Hand Detected"
                    shared_state["confidence"] = 0.0
                new_frame_event.set()
                _draw_model_input_pip(display_frame, None)
                pred_label = "No Hand Detected"
                confidence = 0.0
                hand_detected = False

            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                instant_fps = 1.0 / dt
                fps = instant_fps if fps == 0.0 else (0.85 * fps + 0.15 * instant_fps)

            _draw_hud(
                display_frame=display_frame,
                hand_detected=hand_detected,
                pred_label=pred_label,
                confidence=confidence,
                fps=fps,
                sentence=sentence,
                mode=mode,
            )

            cv2.imshow("Real-Time ASL Recognition", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("c"), ord("C")) and hand_detected and pred_label not in ("No Hand Detected", "-"):
                sentence += pred_label
            elif key == ord(" "):
                sentence += " "
            elif key in (8, 127, ord("b"), ord("B")):
                sentence = sentence[:-1]
            elif key in (ord("m"), ord("M")):
                mode = RECOGNITION_MODES[(RECOGNITION_MODES.index(mode) + 1) % len(RECOGNITION_MODES)]
                with lock:
                    shared_state["mode"] = mode
                    shared_state["reset_buffer"] = True
                    shared_state["pred_label"] = "-" if hand_detected else "No Hand Detected"
                    shared_state["confidence"] = 0.0
                new_frame_event.set()
            elif key in (ord("r"), ord("R")):
                sentence = ""
    finally:
        stop_event.set()
        new_frame_event.set()
        worker.join(timeout=1.0)
        hand_tracker.close()
        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the real-time webcam app."""
    parser = argparse.ArgumentParser(description="Real-time ASL recognition with MediaPipe + TFLite.")
    parser.add_argument("--camera-index", type=int, default=0, help="OpenCV camera device index.")
    parser.add_argument("--backbone", type=str, default=config.BACKBONE, choices=["mobilenet_v2", "efficientnet_b0"])
    parser.add_argument(
        "--num-threads",
        type=int,
        default=config.TFLITE_NUM_THREADS,
        help="Number of CPU threads for the TFLite interpreter (default: 4).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_realtime(
        camera_index=args.camera_index,
        backbone=args.backbone,
        num_threads=args.num_threads,
    )
