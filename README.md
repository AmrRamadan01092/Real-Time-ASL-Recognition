# Real-Time American Sign Language (ASL) Recognition

An end-to-end Deep Learning and Computer Vision system for **36-class ASL Recognition** (`0`–`9` and `a`–`z`), featuring a two-stage Transfer Learning pipeline in TensorFlow/Keras, full test-set evaluation plots, a real-time OpenCV & MediaPipe webcam application with mode switching (`ALL` / `LETTERS` / `NUMBERS`), and a Gradio web demo.

---

## Model Performance & Results

Evaluated on **14,169 unseen test images** (10% stratified test split):
- **Test Accuracy:** `98.55%`
- **Macro F1-Score:** `0.9771`

### Training History & Confusion Matrix
| Training & Validation Curves | Confusion Matrix (36 Classes) |
| :---: | :---: |
| ![Training History](outputs/training_history.png) | ![Confusion Matrix](outputs/confusion_matrix.png) |

---

## Dataset

The model was trained on the **Combined ASL Hand Signs Dataset** containing **141,690 images** across **36 static hand-sign classes** (`0–9` and `a–z`).

- **Download Dataset:** [ASL Hand Signs Dataset on Kaggle](https://www.kaggle.com/datasets/vignonantoine/combinedasldatasets)
- **Setup:** Download and extract the dataset into the project root directory as `combine_asl_dataset/` before running `python src/train.py`.

---

## Project Architecture

```text
CV Project/
├── combine_asl_dataset/        # 36 class folders (0-9, a-z) [Excluded via .gitignore]
├── models/                     # Saved trained models (.keras & .tflite) & class_names.json
├── outputs/                    # Training curves, confusion matrix, classification report
├── src/
│   ├── __init__.py
│   ├── config.py               # Hyperparameters & pathlib relative paths
│   ├── dataset.py              # Stratified 80/10/10 split, preprocessing & augmentation
│   ├── model.py                # MobileNetV2 backbone + custom classification head
│   ├── train.py                # Two-stage training loop & callbacks
│   ├── evaluate.py             # Test-set metrics, confusion matrix & training curves
│   └── realtime_app.py         # OpenCV + MediaPipe live webcam inference with mode switch
├── app_ui.py                   # Gradio web interface (upload & webcam snapshot)
├── run_camera.bat              # One-click Windows launcher for webcam app
├── run_web_ui.bat              # One-click Windows launcher for Gradio web UI
├── requirements.txt            # Python dependencies
└── README.md
