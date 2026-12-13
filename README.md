# Real-Time American Sign Language (ASL) Recognition

An end-to-end Deep Learning and Computer Vision system for **36-class ASL Recognition** (`0`–`9` and `a`–`z`), featuring a two-stage Transfer Learning pipeline in TensorFlow/Keras, full test-set evaluation plots, a real-time OpenCV webcam application with probability smoothing, and a Gradio web demo.

---

## Project Architecture

```text
CV Project/
├── combine_asl_dataset/        # 36 class folders (0-9, a-z)
├── models/                     # Saved trained model (.keras) & class_names.json
├── outputs/                    # Training curves, confusion matrix, classification report
├── src/
│   ├── __init__.py
│   ├── config.py               # Hyperparameters & pathlib relative paths
│   ├── dataset.py              # Stratified 80/10/10 split, preprocessing & augmentation
│   ├── model.py                # MobileNetV2 backbone + custom classification head
│   ├── train.py                # Two-stage training loop & callbacks
│   ├── evaluate.py             # Test-set metrics, confusion matrix & training curves
│   └── realtime_app.py         # OpenCV live webcam inference with ROI & smoothing
├── app_ui.py                   # Gradio web interface (upload & webcam snapshot)
├── run_camera.bat              # One-click Windows launcher for webcam app
├── run_web_ui.bat              # One-click Windows launcher for Gradio web UI
├── requirements.txt            # Python dependencies
└── README.md
```

---

## Technical Highlights

- **Stratified Split (`src/dataset.py`)**: Deterministically splits `./combine_asl_dataset` into **80% Train / 10% Validation / 10% Test** (`seed=42`) and saves sorted class labels to `models/class_names.json`.
- **ASL-Safe Augmentation**: Applies subtle on-the-fly training-only augmentations (`±12°` rotation, `±10%` zoom, `±8%` translation, `±15%` brightness/contrast). **Horizontal and vertical flips are intentionally excluded** because mirroring invalidates ASL hand signs.
- **Class Imbalance Mitigation**: Computes capped balanced class weights so minority digit classes (`0`–`9`) receive fair gradient emphasis alongside letter classes (`a`–`z`).
- **Transfer Learning & Two-Stage Training (`src/model.py`, `src/train.py`)**:
  - **Backbone**: `MobileNetV2` (ImageNet pretrained, `224x224x3`) for high accuracy and low-latency CPU/GPU webcam FPS (also supports `--backbone efficientnet_b0`).
  - **Classification Head**: `GlobalAveragePooling2D -> BatchNormalization -> Dropout(0.3) -> Dense(256, relu) -> Dropout(0.2) -> Dense(36, softmax)`.
  - **Stage 1**: Frozen backbone for 12 epochs (`Adam`, `lr=1e-3`).
  - **Stage 2**: Unfreezes top 30% of backbone layers (keeping `BatchNormalization` layers frozen) for 12 epochs (`Adam`, `lr=1e-5`).
  - **Callbacks**: `ModelCheckpoint` (best `val_accuracy` -> `models/best_asl_model.keras`), `EarlyStopping` (`patience=5`), and `ReduceLROnPlateau`.
- **Evaluation (`src/evaluate.py`)**: Evaluates `models/best_asl_model.keras` on the unseen 10% test split and saves `outputs/training_history.png`, `outputs/confusion_matrix.png`, and `outputs/classification_report.txt`.
- **Real-Time Webcam Inference (`src/realtime_app.py`)**: Uses MediaPipe Hand Tracking (`HandLandmarker` / `mp.solutions.hands`) on the unflipped camera frame for dynamic tight-square hand cropping (`25%` padding) and draws the mirrored hand bounding box, 21 skeleton landmarks, and smoothed (`deque(maxlen=6)`) multi-threaded TFLite (`models/asl_model.tflite`) predictions.

---

## Setup & Installation

Create and activate a virtual environment (recommended), then install dependencies:

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## Usage

Run all commands from the project root (`D:/Python/CV Project`):

### 1. Train the Model (Two-Stage Transfer Learning)
```bash
python src/train.py
```
Optional CLI flags:
```bash
python src/train.py --stage1-epochs 12 --stage2-epochs 12 --batch-size 32 --backbone mobilenet_v2
```

### 2. Evaluate on the Unseen Test Set
Generates `outputs/training_history.png`, `outputs/confusion_matrix.png`, and `outputs/classification_report.txt`:
```bash
python src/evaluate.py
```

### 3. Launch Real-Time Webcam Inference (OpenCV)
```bash
python src/realtime_app.py
```
**Keyboard Controls:**
- `c` — Append current stable sign prediction to the sentence
- `Space` — Add a space
- `b` or `Backspace` — Delete the last character
- `r` — Clear the sentence
- `q` (or `Esc`) — Quit the application

### 4. Launch the Web Demo UI (Gradio)
```bash
python app_ui.py
```
Then open the local URL printed in the terminal (typically `http://127.0.0.1:7860`) to upload an image or capture a webcam snapshot and view the Top-3 ASL predictions.

### 5. One-Click Windows Launchers
After setting up `.venv` and training the model, you can double-click either launcher directly from File Explorer without opening a terminal:
- **`run_camera.bat`** — Launches the real-time OpenCV webcam app (`src/realtime_app.py`) using `.venv\Scripts\python.exe`.
- **`run_web_ui.bat`** — Starts the Gradio web server (`app_ui.py`) and automatically opens `http://127.0.0.1:7860` in your default browser after 4 seconds.
