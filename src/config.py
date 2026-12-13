"""Central configuration and path management for the ASL Recognition system."""

from pathlib import Path

# Resolve project root regardless of current working directory
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Dataset & output directories
DATASET_DIR: Path = PROJECT_ROOT / "combine_asl_dataset"
MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"

# Saved artifacts
BEST_MODEL_PATH: Path = MODELS_DIR / "best_asl_model.keras"
TFLITE_MODEL_PATH: Path = MODELS_DIR / "asl_model.tflite"
HAND_LANDMARKER_PATH: Path = MODELS_DIR / "hand_landmarker.task"
CLASS_NAMES_PATH: Path = MODELS_DIR / "class_names.json"
TRAINING_HISTORY_PATH: Path = OUTPUTS_DIR / "training_history.json"
TRAINING_CURVES_PATH: Path = OUTPUTS_DIR / "training_history.png"
CONFUSION_MATRIX_PATH: Path = OUTPUTS_DIR / "confusion_matrix.png"
CLASSIFICATION_REPORT_PATH: Path = OUTPUTS_DIR / "classification_report.txt"

# Image & dataset hyperparameters
IMAGE_SIZE: tuple[int, int] = (224, 224)
INPUT_SHAPE: tuple[int, int, int] = (224, 224, 3)
BATCH_SIZE: int = 32
SEED: int = 42
NUM_CLASSES: int = 36
VALID_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp"})

# Stratified split ratios (80% train / 10% val / 10% test)
TRAIN_RATIO: float = 0.80
VAL_RATIO: float = 0.10
TEST_RATIO: float = 0.10

# Model & two-stage transfer learning hyperparameters
BACKBONE: str = "mobilenet_v2"  # Supported: "mobilenet_v2", "efficientnet_b0"
STAGE1_EPOCHS: int = 12
STAGE1_LR: float = 1e-3
STAGE2_EPOCHS: int = 12
STAGE2_LR: float = 1e-5
UNFREEZE_TOP_RATIO: float = 0.30

# Callbacks & regularization
EARLY_STOPPING_PATIENCE: int = 5
REDUCE_LR_FACTOR: float = 0.2
REDUCE_LR_PATIENCE: int = 2
MIN_LR: float = 1e-7
MAX_CLASS_WEIGHT: float = 15.0  # Cap inverse class weights for imbalanced digit/letter counts

# Domain-specific augmentation (NO HorizontalFlip or VerticalFlip!)
ROTATION_FACTOR: float = 12.0 / 360.0  # +/- 12 degrees
ZOOM_FACTOR: float = 0.10              # +/- 10%
BRIGHTNESS_FACTOR: float = 0.15        # +/- 15%
CONTRAST_FACTOR: float = 0.15          # +/- 15%
TRANSLATION_FACTOR: float = 0.08       # +/- 8%

# Real-time inference settings
SMOOTHING_WINDOW: int = 6
CONFIDENCE_THRESHOLD: float = 0.40
TFLITE_NUM_THREADS: int = 4
HAND_PADDING_RATIO: float = 0.25  # 25% padding around detected hand bounding box


def ensure_directories() -> None:
    """Create required output directories if they do not exist."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


ensure_directories()
