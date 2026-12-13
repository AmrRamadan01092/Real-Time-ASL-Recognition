"""Dataset scanning, stratified splitting, preprocessing, and augmentation."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from src import config


@dataclass(frozen=True)
class DatasetSplits:
    """Container for stratified train, validation, and test file splits."""

    train_paths: list[str]
    train_labels: list[int]
    val_paths: list[str]
    val_labels: list[int]
    test_paths: list[str]
    test_labels: list[int]
    class_names: list[str]


def get_preprocess_fn(backbone: str = config.BACKBONE) -> Callable:
    """Return the backbone-specific Keras preprocessing function."""
    registry = {
        "mobilenet_v2": tf.keras.applications.mobilenet_v2.preprocess_input,
        "efficientnet_b0": tf.keras.applications.efficientnet.preprocess_input,
    }
    if backbone not in registry:
        raise ValueError(
            f"Unsupported backbone '{backbone}'. Choose from: {list(registry.keys())}"
        )
    return registry[backbone]


def scan_dataset(
    dataset_dir: Path = config.DATASET_DIR,
) -> tuple[list[str], list[int], list[str]]:
    """Scan class subdirectories and collect image paths, integer labels, and class names."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    class_dirs = sorted([d for d in dataset_dir.iterdir() if d.is_dir()])
    if not class_dirs:
        raise ValueError(f"No class subdirectories found in {dataset_dir}")

    class_names = [d.name for d in class_dirs]
    file_paths: list[str] = []
    labels: list[int] = []

    for label_idx, class_dir in enumerate(class_dirs):
        images = sorted(
            p
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in config.VALID_IMAGE_EXTENSIONS
        )
        for img_path in images:
            file_paths.append(str(img_path))
            labels.append(label_idx)

    if not file_paths:
        raise ValueError(f"No valid images found inside {dataset_dir}")

    return file_paths, labels, class_names


def save_class_names(
    class_names: list[str], path: Path = config.CLASS_NAMES_PATH
) -> None:
    """Persist the ordered list of class labels to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)


def load_class_names(path: Path = config.CLASS_NAMES_PATH) -> list[str]:
    """Load the ordered list of class labels from JSON."""
    if not path.exists():
        raise FileNotFoundError(f"Class names file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def create_stratified_splits(
    dataset_dir: Path = config.DATASET_DIR,
    seed: int = config.SEED,
) -> DatasetSplits:
    """Create deterministic 80/10/10 stratified train/validation/test splits."""
    file_paths, labels, class_names = scan_dataset(dataset_dir)

    val_test_ratio = config.VAL_RATIO + config.TEST_RATIO
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        file_paths,
        labels,
        test_size=val_test_ratio,
        stratify=labels,
        random_state=seed,
    )

    relative_test_ratio = config.TEST_RATIO / val_test_ratio
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=relative_test_ratio,
        stratify=temp_labels,
        random_state=seed,
    )

    return DatasetSplits(
        train_paths=train_paths,
        train_labels=train_labels,
        val_paths=val_paths,
        val_labels=val_labels,
        test_paths=test_paths,
        test_labels=test_labels,
        class_names=class_names,
    )


def compute_balanced_class_weights(
    train_labels: list[int],
    max_weight: float = config.MAX_CLASS_WEIGHT,
) -> dict[int, float]:
    """Compute capped balanced class weights to mitigate digit/letter imbalance."""
    unique_classes = np.unique(train_labels)
    raw_weights = compute_class_weight(
        class_weight="balanced",
        classes=unique_classes,
        y=np.asarray(train_labels),
    )
    capped_weights = np.clip(raw_weights, 1.0, max_weight)
    return {int(cls): float(w) for cls, w in zip(unique_classes, capped_weights)}


def build_augmentation_pipeline() -> tf.keras.Sequential:
    """Create ASL-safe on-the-fly augmentation pipeline (no horizontal/vertical flips)."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(
                factor=config.ROTATION_FACTOR,
                fill_mode="nearest",
                seed=config.SEED,
            ),
            tf.keras.layers.RandomZoom(
                height_factor=config.ZOOM_FACTOR,
                fill_mode="nearest",
                seed=config.SEED,
            ),
            tf.keras.layers.RandomTranslation(
                height_factor=config.TRANSLATION_FACTOR,
                width_factor=config.TRANSLATION_FACTOR,
                fill_mode="nearest",
                seed=config.SEED,
            ),
            tf.keras.layers.RandomBrightness(
                factor=config.BRIGHTNESS_FACTOR,
                value_range=(0, 255),
                seed=config.SEED,
            ),
            tf.keras.layers.RandomContrast(
                factor=config.CONTRAST_FACTOR,
                value_range=(0, 255),
                seed=config.SEED,
            ),
        ],
        name="asl_augmentation",
    )


def _decode_and_resize(file_path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Read an image file, decode as RGB, and resize to target dimensions in [0, 255]."""
    raw_bytes = tf.io.read_file(file_path)
    image = tf.io.decode_image(raw_bytes, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, config.IMAGE_SIZE, method=tf.image.ResizeMethod.BILINEAR)
    image = tf.cast(image, tf.float32)
    return image, label


def build_tf_dataset(
    file_paths: list[str],
    labels: list[int],
    is_training: bool,
    backbone: str = config.BACKBONE,
    batch_size: int = config.BATCH_SIZE,
) -> tf.data.Dataset:
    """Build an optimized tf.data.Dataset pipeline with optional training augmentation."""
    preprocess_fn = get_preprocess_fn(backbone)
    ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))

    if is_training:
        buffer_size = min(len(file_paths), 10000)
        ds = ds.shuffle(buffer_size=buffer_size, seed=config.SEED, reshuffle_each_iteration=True)

    ds = ds.map(_decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)

    if is_training:
        augmenter = build_augmentation_pipeline()

        def augment_and_preprocess(images: tf.Tensor, y: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
            images = augmenter(images, training=True)
            images = tf.clip_by_value(images, 0.0, 255.0)
            images = preprocess_fn(images)
            return images, y

        ds = ds.map(augment_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(
            lambda images, y: (preprocess_fn(images), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    return ds.prefetch(tf.data.AUTOTUNE)


def get_datasets(
    dataset_dir: Path = config.DATASET_DIR,
    backbone: str = config.BACKBONE,
    batch_size: int = config.BATCH_SIZE,
    save_labels: bool = True,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, DatasetSplits, dict[int, float]]:
    """Prepare train, validation, and test tf.data.Datasets along with splits and class weights."""
    config.ensure_directories()
    splits = create_stratified_splits(dataset_dir=dataset_dir, seed=config.SEED)

    if save_labels:
        save_class_names(splits.class_names, config.CLASS_NAMES_PATH)

    train_ds = build_tf_dataset(
        splits.train_paths, splits.train_labels, is_training=True, backbone=backbone, batch_size=batch_size
    )
    val_ds = build_tf_dataset(
        splits.val_paths, splits.val_labels, is_training=False, backbone=backbone, batch_size=batch_size
    )
    test_ds = build_tf_dataset(
        splits.test_paths, splits.test_labels, is_training=False, backbone=backbone, batch_size=batch_size
    )
    class_weights = compute_balanced_class_weights(splits.train_labels)

    return train_ds, val_ds, test_ds, splits, class_weights


def preprocess_image_array(
    image_rgb: np.ndarray,
    backbone: str = config.BACKBONE,
) -> np.ndarray:
    """Resize and preprocess an RGB numpy array (H, W, 3) into a model-ready batch (1, 224, 224, 3)."""
    preprocess_fn = get_preprocess_fn(backbone)
    tensor = tf.convert_to_tensor(image_rgb, dtype=tf.float32)
    resized = tf.image.resize(tensor, config.IMAGE_SIZE, method=tf.image.ResizeMethod.BILINEAR)
    batch = tf.expand_dims(resized, axis=0)
    return preprocess_fn(batch.numpy())
