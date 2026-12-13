# 🤟 Real-Time American Sign Language (ASL) Recognition

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=for-the-badge&logo=google&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-UI-F97316?style=for-the-badge)

An end-to-end **Computer Vision & Deep Learning** system that translates **36 static ASL hand gestures** (`0–9` and `A–Z`) into text in real time via webcam or web interface.

---

## ✨ Key Features

- 🎯 **High Recognition Accuracy:** Achieves **98.55% Test Accuracy** and **0.9771 Macro F1-Score** across 14,169 unseen test images.
- 🖐️ **Smart Hand Tracking:** Uses **Google MediaPipe** to detect 21 hand landmarks and dynamically crop the hand region regardless of background clutter.
- ⚡ **Low-Latency Inference:** Powered by a quantized **TensorFlow Lite (TFLite)** model with multi-threading and prediction smoothing for smooth real-time FPS.
- 🎛️ **Dynamic Mode Switching (`M`):** Toggle live between `ALL` (36 classes), `LETTERS` (`A–Z`), and `NUMBERS` (`0–9`) to eliminate ambiguity between visually similar signs.
- 🌐 **Dual Interfaces:** Includes a real-time **OpenCV Webcam App** with sentence builder and an interactive **Gradio Web UI**.

---

## 📊 Model Performance & Results

| 📈 Training & Validation Curves | 🧩 Confusion Matrix (36 Classes) |
| :---: | :---: |
| ![Training History](outputs/training_history.png) | ![Confusion Matrix](outputs/confusion_matrix.png) |

- **Backbone Architecture:** `MobileNetV2` (Transfer Learning: Frozen feature extraction + selective top-30% fine-tuning).
- **ASL-Safe Augmentation:** Rotation (`±12°`), Zoom (`±10%`), Shift (`±8%`), and Brightness/Contrast adjustments *(flips excluded to preserve sign semantics)*.

---

## 🗂️ Dataset

- **Source:** [ASL Hand Signs Dataset on Kaggle](https://www.kaggle.com/datasets/vignonantoine/combinedasldatasets)
- **Scale:** **141,690 images** across **36 classes** (`0–9`, `a–z`), split deterministically into **80% Train / 10% Validation / 10% Test**.
- **Setup:** Extract the dataset as `combine_asl_dataset/` in the project root before retraining.

---

## 🏗️ Project Structure

```text
Real-Time-ASL-Recognition/
├── models/             # Trained .keras & .tflite models, class_names.json, hand_landmarker.task
├── outputs/            # Training curves, confusion matrix, classification report
├── src/
│   ├── config.py       # Hyperparameters & project paths
│   ├── dataset.py      # Stratified split, preprocessing & ASL-safe augmentation
│   ├── model.py        # MobileNetV2 architecture & custom classification head
│   ├── train.py        # Two-stage Transfer Learning pipeline
│   ├── evaluate.py     # Test-set evaluation & visualization generator
│   └── realtime_app.py # Real-time OpenCV + MediaPipe webcam application
├── app_ui.py           # Gradio web demo interface
├── run_camera.bat      # One-click Windows launcher (Webcam App)
├── run_web_ui.bat      # One-click Windows launcher (Web UI)
└── requirements.txt    # Project dependencies
```

## 🚀 Quick Start

### 1️⃣ Install Dependencies
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2️⃣ Run Real-Time Webcam App
```bash
python src/realtime_app.py
# Or double-click run_camera.bat on Windows
```
**🎮 Webcam Shortcuts:**
- `M` — Switch Mode (`ALL` / `LETTERS` / `NUMBERS`)
- `C` — Capture current sign into sentence
- `Space` — Add space | `B` — Backspace | `R` — Reset sentence | `Q` — Quit

### 3️⃣ Run Gradio Web Interface
```bash
python app_ui.py
# Or double-click run_web_ui.bat on Windows
```
