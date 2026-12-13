"""Evaluation and visualization pipeline for the trained ASL recognition model."""

import argparse
import json
import sys
from pathlib import Path

# Ensure project root is on sys.path whether executed as `python src/evaluate.py` or `python -m src.evaluate`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from src import config
from src.dataset import build_tf_dataset, create_stratified_splits, load_class_names


def plot_training_history(
    history_path: Path = config.TRAINING_HISTORY_PATH,
    output_path: Path = config.TRAINING_CURVES_PATH,
) -> None:
    """Plot Training vs. Validation Accuracy and Loss curves from saved history JSON."""
    if not history_path.exists():
        print(f"[WARN] Training history not found at {history_path}; skipping training curves plot.")
        return

    with history_path.open("r", encoding="utf-8") as f:
        history = json.load(f)

    acc = history.get("accuracy", [])
    val_acc = history.get("val_accuracy", [])
    loss = history.get("loss", [])
    val_loss = history.get("val_loss", [])
    stage1_epochs = history.get("stage1_epochs", 0)

    if not acc or not loss:
        print("[WARN] Empty training history; skipping training curves plot.")
        return

    epochs = range(1, len(acc) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy subplot
    axes[0].plot(epochs, acc, label="Train Accuracy", marker="o", markersize=3)
    axes[0].plot(epochs, val_acc, label="Val Accuracy", marker="s", markersize=3)
    if 0 < stage1_epochs < len(acc):
        axes[0].axvline(
            x=stage1_epochs + 0.5,
            color="gray",
            linestyle="--",
            label="Stage 2 Fine-Tuning",
        )
    axes[0].set_title("Training vs. Validation Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, alpha=0.3)

    # Loss subplot
    axes[1].plot(epochs, loss, label="Train Loss", marker="o", markersize=3)
    axes[1].plot(epochs, val_loss, label="Val Loss", marker="s", markersize=3)
    if 0 < stage1_epochs < len(loss):
        axes[1].axvline(
            x=stage1_epochs + 0.5,
            color="gray",
            linestyle="--",
            label="Stage 2 Fine-Tuning",
        )
    axes[1].set_title("Training vs. Validation Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("ASL Classifier Two-Stage Training History", fontsize=14, fontweight="bold")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved training curves to: {output_path}")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    test_accuracy: float,
    output_path: Path = config.CONFUSION_MATRIX_PATH,
) -> None:
    """Plot and save a readable 36x36 row-normalized Confusion Matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_normalized = np.divide(
        cm.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_sums != 0,
    )

    fig, ax = plt.subplots(figsize=(22, 18))
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=0.0,
        vmax=1.0,
        annot_kws={"size": 7},
        cbar_kws={"label": "Row-Normalized Recall"},
        ax=ax,
    )
    ax.set_title(
        f"36-Class ASL Confusion Matrix (Normalized) | Test Accuracy: {test_accuracy * 100:.2f}%",
        fontsize=16,
        fontweight="bold",
        pad=16,
    )
    ax.set_xlabel("Predicted Label", fontsize=13)
    ax.set_ylabel("True Label", fontsize=13)
    plt.xticks(rotation=0, fontsize=10)
    plt.yticks(rotation=0, fontsize=10)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved confusion matrix to: {output_path}")


def evaluate(
    backbone: str = config.BACKBONE,
    batch_size: int = config.BATCH_SIZE,
) -> None:
    """Load the best saved model and evaluate it on the unseen 10% test split."""
    config.ensure_directories()

    if not config.BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {config.BEST_MODEL_PATH}. Run `python src/train.py` first."
        )

    print(f"[INFO] Loading model from: {config.BEST_MODEL_PATH}")
    model = tf.keras.models.load_model(config.BEST_MODEL_PATH)

    splits = create_stratified_splits(dataset_dir=config.DATASET_DIR, seed=config.SEED)
    class_names = (
        load_class_names(config.CLASS_NAMES_PATH)
        if config.CLASS_NAMES_PATH.exists()
        else splits.class_names
    )

    test_ds = build_tf_dataset(
        splits.test_paths,
        splits.test_labels,
        is_training=False,
        backbone=backbone,
        batch_size=batch_size,
    )

    print(f"[INFO] Evaluating on {len(splits.test_paths)} unseen test images...")
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=1)

    y_probs = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(y_probs, axis=1)
    y_true = np.asarray(splits.test_labels)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    summary_header = (
        f"Test Samples : {len(y_true)}\n"
        f"Test Loss    : {test_loss:.4f}\n"
        f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy * 100:.2f}%)\n"
        + "=" * 72
        + "\n"
    )
    full_report = summary_header + report

    print("\n" + full_report)
    with config.CLASSIFICATION_REPORT_PATH.open("w", encoding="utf-8") as f:
        f.write(full_report)
    print(f"[INFO] Saved classification report to: {config.CLASSIFICATION_REPORT_PATH}")

    plot_training_history()
    plot_confusion_matrix(y_true=y_true, y_pred=y_pred, class_names=class_names, test_accuracy=float(test_accuracy))


def parse_args() -> argparse.Namespace:
    """Parse optional CLI overrides for evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate the trained 36-class ASL model.")
    parser.add_argument("--backbone", type=str, default=config.BACKBONE, choices=["mobilenet_v2", "efficientnet_b0"])
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(backbone=args.backbone, batch_size=args.batch_size)
