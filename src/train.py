"""Two-stage training pipeline for the ASL recognition model."""

import argparse
import json
import sys
from pathlib import Path

# Ensure project root is on sys.path whether executed as `python src/train.py` or `python -m src.train`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tensorflow as tf

from src import config
from src.dataset import get_datasets
from src.model import build_asl_model, unfreeze_top_layers


def set_global_seed(seed: int = config.SEED) -> None:
    """Set Python, NumPy, and TensorFlow random seeds for reproducibility."""
    tf.keras.utils.set_random_seed(seed)


def _create_callbacks(initial_best_val_acc: float | None = None) -> list[tf.keras.callbacks.Callback]:
    """Create ModelCheckpoint, EarlyStopping, and ReduceLROnPlateau callbacks."""
    checkpoint_kwargs: dict = {
        "filepath": str(config.BEST_MODEL_PATH),
        "monitor": "val_accuracy",
        "mode": "max",
        "save_best_only": True,
        "verbose": 1,
    }
    if initial_best_val_acc is not None:
        checkpoint_kwargs["initial_value_threshold"] = initial_best_val_acc

    return [
        tf.keras.callbacks.ModelCheckpoint(**checkpoint_kwargs),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=config.REDUCE_LR_FACTOR,
            patience=config.REDUCE_LR_PATIENCE,
            min_lr=config.MIN_LR,
            verbose=1,
        ),
    ]


def _merge_histories(
    h1: dict[str, list[float]],
    h2: dict[str, list[float]],
) -> dict[str, object]:
    """Combine Stage 1 and Stage 2 training metrics into a single serializable dictionary."""
    merged: dict[str, object] = {}
    for metric in ("accuracy", "val_accuracy", "loss", "val_loss"):
        vals1 = [float(v) for v in h1.get(metric, [])]
        vals2 = [float(v) for v in h2.get(metric, [])]
        merged[metric] = vals1 + vals2
    merged["stage1_epochs"] = len(h1.get("loss", []))
    merged["stage2_epochs"] = len(h2.get("loss", []))
    return merged


def train(
    backbone: str = config.BACKBONE,
    batch_size: int = config.BATCH_SIZE,
    stage1_epochs: int = config.STAGE1_EPOCHS,
    stage2_epochs: int = config.STAGE2_EPOCHS,
    use_class_weights: bool = True,
) -> dict[str, object]:
    """Run two-stage transfer learning and save best weights and training history."""
    config.ensure_directories()
    set_global_seed(config.SEED)

    print(f"[INFO] Loading dataset from: {config.DATASET_DIR}")
    train_ds, val_ds, _test_ds, splits, class_weights = get_datasets(
        dataset_dir=config.DATASET_DIR,
        backbone=backbone,
        batch_size=batch_size,
        save_labels=True,
    )
    print(
        f"[INFO] Classes: {len(splits.class_names)} | "
        f"Train: {len(splits.train_paths)} | "
        f"Val: {len(splits.val_paths)} | "
        f"Test: {len(splits.test_paths)}"
    )
    print(f"[INFO] Saved class names to: {config.CLASS_NAMES_PATH}")

    fit_class_weight = class_weights if use_class_weights else None

    # ------------------------------------------------------------------
    # Stage 1: Feature Extraction (frozen backbone)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print(f"STAGE 1: Feature Extraction ({backbone}, lr={config.STAGE1_LR})")
    print("=" * 60)
    model, base_model = build_asl_model(
        num_classes=len(splits.class_names),
        backbone=backbone,
        input_shape=config.INPUT_SHAPE,
        weights="imagenet",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.STAGE1_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    history_stage1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=stage1_epochs,
        callbacks=_create_callbacks(),
        class_weight=fit_class_weight,
    )

    stage1_best_val_acc = max(history_stage1.history.get("val_accuracy", [0.0]))
    print(f"[INFO] Stage 1 best val_accuracy: {stage1_best_val_acc:.4f}")

    # ------------------------------------------------------------------
    # Stage 2: Fine-Tuning (unfreeze top 30% of backbone)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print(
        f"STAGE 2: Fine-Tuning top {int(config.UNFREEZE_TOP_RATIO * 100)}% "
        f"layers (lr={config.STAGE2_LR})"
    )
    print("=" * 60)
    unfrozen_count = unfreeze_top_layers(
        base_model=base_model,
        unfreeze_ratio=config.UNFREEZE_TOP_RATIO,
    )
    print(f"[INFO] Unfroze {unfrozen_count} / {len(base_model.layers)} backbone layers.")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.STAGE2_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    history_stage2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=stage2_epochs,
        callbacks=_create_callbacks(initial_best_val_acc=stage1_best_val_acc),
        class_weight=fit_class_weight,
    )

    merged_history = _merge_histories(history_stage1.history, history_stage2.history)
    with config.TRAINING_HISTORY_PATH.open("w", encoding="utf-8") as f:
        json.dump(merged_history, f, indent=2)

    print(f"\n[INFO] Best model saved to: {config.BEST_MODEL_PATH}")
    print(f"[INFO] Training history saved to: {config.TRAINING_HISTORY_PATH}")
    return merged_history


def parse_args() -> argparse.Namespace:
    """Parse optional CLI overrides for training."""
    parser = argparse.ArgumentParser(description="Train the 36-class ASL classifier.")
    parser.add_argument("--backbone", type=str, default=config.BACKBONE, choices=["mobilenet_v2", "efficientnet_b0"])
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--stage1-epochs", type=int, default=config.STAGE1_EPOCHS)
    parser.add_argument("--stage2-epochs", type=int, default=config.STAGE2_EPOCHS)
    parser.add_argument("--no-class-weights", action="store_true", help="Disable balanced class weights.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        backbone=args.backbone,
        batch_size=args.batch_size,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        use_class_weights=not args.no_class_weights,
    )
