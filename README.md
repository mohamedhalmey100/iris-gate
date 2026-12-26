# IRISGATE – Smart Gate Iris Recognition System

A complete AI system for identity verification via **Iris Recognition** to control smart gates, designed to run on **Raspberry Pi** devices with a camera and an **Arduino** controller, and equipped with a graphical user interface (GUI) and a check-in/check-out attendance system.

---

## 📁 Project Structure

```text
IRISGATE/
├── camera.py                        # Camera control (capture, init, mobile camera support)
├── eye_detect.py                    # Eye detection and iris localization (MediaPipe + Iris-Haar + HoughCircles)
├── iris_segment.py                  # Image quality check, iris sharpness score (0-100%), and preprocessing (224×224)
├── iris_decision.py                 # Accept/reject decision policy at the frame level (Policy & decide)
├── iris_access.py                   # Model (IrisNet + ArcFace), training, evaluation, export, and encrypted storage
├── main.py                          # Live run loop (GUI / Headless + Serial)
├── gui.py                           # Full graphical interface (verify, register, check-in/out, attendance log)
├── collect_samples.py               # Tool to collect samples from the camera for calibration
├── run_gui.bat / run_gui.sh         # Run the interface with one click after unzipping
├── requirements.txt                 # Required libraries
├── iris_model.pt                    # Trained model (PyTorch Checkpoint)
├── iris_model_scripted.pt           # TorchScript version ready for deployment
├── iris_model_eval_report.json      # Evaluation report on the test set
├── iris_model_confusion_matrix.npy  # Confusion matrix (100×100)
├── prepared_iris_data.zip           # NOT included - download separately (see Dataset section)
├── PROJECT_DOCUMENTATION.md         # Detailed technical documentation for the project
└── README.md                        # This file
```

> **Note:** The following files are created automatically on first run and are not included in the package:
> - `company.db` (encrypted employee database)
> - `attendance.db` (check-in/check-out attendance database)
> - `secret.key` (Fernet encryption key)

## 📦 Dataset

The eye images used to train and evaluate the model are **not included in this repository** - only the code, the trained models and the evaluation report are published here. Download the dataset from its original source and point the training/evaluation commands at the downloaded folder (`--data <path>`).

- **CASIA-Iris-Thousand** - Center for Biometrics and Security Research (CASIA), official page: http://www.cbsr.ia.ac.cn/china/Iris%20Databases%20CH.asp
- Kaggle mirror: https://www.kaggle.com/datasets/sondosaabed/casia-iris-thousand

This project uses a 100-subject subset of that dataset (20,000 images in total).

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run

### 1. Run the graphical interface (GUI) — recommended
You can run it directly with one click after unzipping:
- **Windows:** double-click `run_gui.bat`
- **Linux / Raspberry Pi:** run `./run_gui.sh`

Or manually from the terminal:
```bash
# Windows (PowerShell)
$env:IRIS_ADMIN_PIN="12345"
python gui.py --model iris_model.pt

# Windows (CMD)
set IRIS_ADMIN_PIN=12345
python gui.py --model iris_model.pt

# Linux / Raspberry Pi
export IRIS_ADMIN_PIN=12345
python3 gui.py --model iris_model.pt
```
**GUI features (`gui.py`):**
- **Verify:** recognize the person and display their details.
- **Check-In:** record the employee's check-in in the attendance database (`attendance.db`).
- **Check-Out:** record the employee's check-out and update their status.
- **Register:** register a new employee (requires `IRIS_ADMIN_PIN`).
- **Live iris localization:** draw the actual iris circle and pupil center on the camera feed.

### 2. Run from the terminal (CLI / Headless on Raspberry Pi)
```bash
# Normal mode with a display window
python main.py --model iris_model.pt

# Headless mode (SSH / Raspberry Pi) with Arduino
python main.py --model iris_model.pt --headless --serial /dev/ttyUSB0
```

---

## 🧠 Training, Evaluation and Export

### Unzip the data (when retraining or evaluating)
```bash
# Linux / macOS
unzip prepared_iris_data.zip -d prepared_iris_data

# Windows (PowerShell)
Expand-Archive prepared_iris_data.zip -DestinationPath prepared_iris_data
```

### Training (Train)
```bash
python iris_access.py train --data prepared_iris_data/folders --epochs 30 --out iris_model.pt
```

### Evaluation (Evaluate on the Test Set)
```bash
python iris_access.py eval --data prepared_iris_data/folders/test --model iris_model.pt
```

### Export for deployment (TorchScript / ONNX)
```bash
python iris_access.py export --model iris_model.pt --onnx
```

---

## 📊 Current Evaluation Results (`iris_model_eval_report.json`)

| Metric | Value |
|---------|--------|
| **Test Images / Identities** | 300 images / 100 identities |
| **Accuracy (1-NN)** | 92.33% |
| **Macro Precision** | 96.50% |
| **Macro Recall** | 92.33% |
| **Macro F1-Score** | 93.91% |
| **EER (Equal Error Rate)** | 4.29% |
| **FAR @ 0.001** | 0.092% |
| **FRR @ 0.001** | 14.67% |
| **Inference Latency (Mean / P95)** | 8.07 ms / 12.63 ms |

---

For more details about the software architecture, algorithms, and security, see [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md).
