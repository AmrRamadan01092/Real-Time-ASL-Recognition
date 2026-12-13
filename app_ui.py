"""Gradio web interface for 36-class ASL image upload & webcam snapshot inference."""

import sys
from pathlib import Path

# Ensure project root is on sys.path regardless of current working directory
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr
import numpy as np
import tensorflow as tf

from src import config
from src.dataset import load_class_names, preprocess_image_array

_MODEL: tf.keras.Model | None = None
_CLASS_NAMES: list[str] | None = None


def _load_artifacts() -> tuple[tf.keras.Model, list[str]]:
    """Lazy-load and cache the trained model and class label mapping."""
    global _MODEL, _CLASS_NAMES

    if _MODEL is not None and _CLASS_NAMES is not None:
        return _MODEL, _CLASS_NAMES

    if not config.BEST_MODEL_PATH.exists():
        raise gr.Error(
            f"Trained model not found at '{config.BEST_MODEL_PATH}'. "
            "Please run `python src/train.py` first."
        )
    if not config.CLASS_NAMES_PATH.exists():
        raise gr.Error(
            f"Class names mapping not found at '{config.CLASS_NAMES_PATH}'. "
            "Please run `python src/train.py` first."
        )

    _MODEL = tf.keras.models.load_model(config.BEST_MODEL_PATH)
    _CLASS_NAMES = load_class_names(config.CLASS_NAMES_PATH)
    return _MODEL, _CLASS_NAMES


def predict_asl(image: np.ndarray | None) -> dict[str, float]:
    """Predict Top-3 ASL characters/digits with confidence scores for an RGB image."""
    if image is None:
        return {}

    model, class_names = _load_artifacts()

    # Handle grayscale or RGBA inputs cleanly by normalizing to 3-channel RGB
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    elif image.shape[-1] == 4:
        image = image[..., :3]

    batch = preprocess_image_array(image, backbone=config.BACKBONE)
    probs = model(batch, training=False).numpy()[0]

    top_indices = np.argsort(probs)[::-1][:3]
    return {f"Sign '{class_names[idx]}'": float(probs[idx]) for idx in top_indices}


def build_interface() -> gr.Interface:
    """Create the Gradio web demo interface."""
    return gr.Interface(
        fn=predict_asl,
        inputs=gr.Image(
            sources=["upload", "webcam"],
            type="numpy",
            label="Upload Hand Sign Image or Capture Webcam Snapshot",
        ),
        outputs=gr.Label(num_top_classes=3, label="Top-3 Predicted ASL Signs"),
        title="Real-Time American Sign Language (ASL) Recognition",
        description=(
            "Upload a cropped hand-sign image or capture a webcam snapshot to classify "
            "36 ASL classes (digits 0-9 and letters a-z) with Top-3 confidence scores."
        ),
        flagging_mode="never",
    )


if __name__ == "__main__":
    demo = build_interface()
    demo.launch()
