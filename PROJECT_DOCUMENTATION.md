# IRISGATE – Iris Recognition Identity Verification System
## Smart Gate Iris Recognition Access Control System

---

## 📋 Project Overview

**IRISGATE** is a complete AI system for verifying people's identity through **Iris Recognition** and controlling the opening and closing of smart gates. The system is designed to run on **Raspberry Pi** devices with a regular camera and an **Arduino** controller to open the door.

### Key Features:
- 🔍 Accurate identity recognition via the iris
- 🎥 Live camera feed with real-time iris localization
- 🖥️ Full graphical interface (GUI) for control
- ✅ Check-In / Check-Out attendance system
- ➕ Registering new employees with Admin PIN protection
- 🔐 Encrypted storage of biometric data (Fernet encryption)
- 🚪 Gate control via Arduino (Serial Communication)
- 📊 Full model evaluation with all metrics

---

## 📁 File Structure

```
iris/
├── camera.py              ← Camera control
├── eye_detect.py           ← Eye detection and iris localization (MediaPipe + Haar)
├── iris_segment.py         ← Image quality check + preprocessing
├── iris_access.py          ← Model + training + evaluation + security system
├── main.py                 ← Live run loop (Terminal/CLI)
├── gui.py                  ← Graphical interface (Tkinter GUI)
├── requirements.txt        ← Required libraries
├── iris_model.pt           ← Trained model (Checkpoint)
├── iris_model_scripted.pt  ← TorchScript version for deployment
├── company.db              ← Encrypted employee database
├── attendance.db           ← Check-in/check-out attendance database
├── secret.key              ← Encryption key (Fernet)
└── prepared_iris_data.zip  ← Training and test data
```

---

## 📊 Data (Dataset)

### Source
Iris image data was used from a specialized dataset containing high-quality iris images. The data is pre-prepared and properly split to prevent Data Leakage.

### Split
The data is divided into 3 separate sets:

| Set | Number of images | Purpose |
|----------|-----------|-------|
| **Train** | 1,400 images | Model training |
| **Validation** | 300 images | Monitoring performance during training |
| **Test** | 300 images | Final evaluation (never used in training) |

- **Number of identities:** 100 people (`P_000` to `P_099`)
- **Per person:** ~14 training images + 3 validation images + 3 test images
- **Split:** by images, not by people — the same 100 people are in all sets but with different images

### Data structure
```
prepared_iris_data/
├── folders/
│   ├── train/          ← 100 folders (P_000..P_099) × ~14 images
│   ├── val/            ← 100 folders × 3 images
│   └── test/           ← 100 folders × 3 images
├── arrays/
│   ├── X_train.npy     ← NumPy arrays of the images
│   ├── y_train.npy     ← Labels
│   ├── X_val.npy
│   ├── y_val.npy
│   ├── X_test.npy
│   └── y_test.npy
└── label_mapping.csv   ← Map linking identities to numbers
```

### Why is this split important?
In the original version the code read the whole `folders` directory, so it found `train/P_000`, `val/P_000`, `test/P_000` as **3 different classes** (300 instead of 100)! This caused **Data Leakage** — the model saw images of the same person in training and testing. This was fixed so training reads only from `folders/train` and validation only from `folders/val`.

---

## 🧠 Model (Model Architecture)

### Architecture: IrisNet

The model is built on **MobileNetV3-Small** as a backbone with a custom head for extracting iris fingerprints:

```
Input Image (224×224×3)
        │
        ▼
┌─────────────────────┐
│   MobileNetV3-Small  │  ← Pretrained on ImageNet
│   (Features)         │  ← Fine-tuned on iris images
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│  AdaptiveAvgPool2d   │  ← converts any size → 1×1
│       (1×1)          │
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│   Embedding Head     │
│  ├─ Flatten          │
│  ├─ Dropout(0.2)     │  ← to prevent Overfitting
│  ├─ Linear(576→128)  │  ← dimensionality reduction
│  └─ BatchNorm1d(128) │
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│   L2 Normalize       │  ← normalizing the embedding onto the unit sphere
└─────────────────────┘
        │
        ▼
   128-d Embedding       ← digital iris fingerprint
```

### Why MobileNetV3-Small?
- **Light and fast:** only ~2.5 million parameters — suitable for Raspberry Pi
- **Pretrained:** benefits from ImageNet features to learn better from little data
- **High efficiency:** NAS-optimized design with Squeeze-and-Excitation blocks
- **Inference time:** ~5ms on a normal CPU (far less than the 1.5 second budget)

### Loss function: ArcFace

Instead of plain Cross-Entropy, **ArcFace Loss** was used to train the model:

$$L_{ArcFace} = -\log \frac{e^{s \cdot \cos(\theta_{y_i} + m)}}{e^{s \cdot \cos(\theta_{y_i} + m)} + \sum_{j \neq y_i} e^{s \cdot \cos \theta_j}}$$

| Parameter | Value | Function |
|---------|--------|---------|
| `s` (scale) | 30.0 | Scales the logits to speed up training |
| `m` (margin) | 0.3 | Angular margin between classes for better separation |
| `EMB_DIM` | 128 | Iris fingerprint dimension |

**Why ArcFace?** Because it forces the model to produce embeddings that are far apart for different people and close for the same person — and that is exactly what we need in identity verification.

### Training parameters

| Parameter | Value |
|---------|--------|
| Optimizer | AdamW (weight_decay=1e-4) |
| Learning Rate | backbone: 1e-4, head: 1e-3 |
| Scheduler | CosineAnnealingLR |
| Batch Size | 64 |
| Epochs | 30 |
| Augmentation | Rotation (±10°), Scale (0.95-1.05), Brightness, Gaussian Blur |

---

## 🔄 Processing Pipeline

### 1. Image capture (`camera.py`)

```python
class Camera:
    def __init__(self, cam_id=0, width=1280, height=720)
    def warm_up(self, n=10)    # ignore the first 10 frames (auto-exposure)
    def get_frame(self)         # read a frame from the camera
    def release(self)           # release the camera
```

### 2. Eye detection (`eye_detect.py`)

It uses **two methods** depending on what is available:

**Primary method — MediaPipe FaceMesh:**
- Uses 468+ face landmarks
- Landmark number **468** = center of the right iris
- Crops 120×120 pixels around the center

**Alternative method — Haar Cascades:**
- If MediaPipe is not available (for example on an old Raspberry Pi)
- Uses `haarcascade_frontalface_default` + `haarcascade_eye`
- Less accurate but lighter

**Iris localization on screen:**
After cropping the eye, it uses **HoughCircles** to detect the actual iris boundaries and draws them:
- A cyan circle around the iris boundaries
- A red dot at the pupil center
- The word "IRIS" above the circle

**Important fix:** in the original version, `cv2.circle()` drew on the `frame` **before** cropping `eye_crop`. Because NumPy slicing returns a view (not a copy), the circles polluted the iris image before it entered the model! This was fixed with `.copy()` before any drawing.

### 3. Quality check (`iris_segment.py`)

```python
class IrisSegment:
    def check_quality(self, eye_crop)  → (ok: bool, reason: str)
    def process(self, eye_crop)        → 224×224 grayscale uint8
```

**The quality check verifies:**

| Check | Criterion | Goal |
|-------|---------|-------|
| **Blur Score** | Laplacian variance ≥ 30 | Reject blurred images |
| **Brightness** | 40 ≤ mean ≤ 220 | Reject dark or washed-out images |

**Preprocessing:**
1. Convert to Grayscale
2. Gaussian Blur (5×5) — smoothing
3. CLAHE (Contrast Limited Adaptive Histogram Equalization) — improving local contrast
4. Resize to 224×224

### 4. Extracting the iris and converting it to a Tensor (`iris_access.py`)

```
raw image → segment_iris() → 224×224 grayscale
                                    ↓
                            gray_to_tensor()
                                    ↓
                     Stack 3 channels → /255 → ImageNet normalize
                                    ↓
                     Tensor [3, 224, 224] → IrisNet → 128-d embedding
```

**ImageNet normalization:**
```python
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]
```

**`segment_iris()` does:**
1. Convert to Grayscale
2. Gaussian Blur (7×7)
3. HoughCircles to detect the iris circle
4. Crop according to the detected circle
5. Resize to 224×224
6. CLAHE for contrast
7. If no circle was found → fallback: crop from the center

### 5. Comparison and verification

```
Embedding (128-d) × Stored Embeddings → Cosine Similarity → Score ≥ Threshold?
                                                                    ↓
                                                            ✔ Granted / ✘ Denied
```

- **Cosine Similarity** between the current embedding and all stored embeddings
- If the highest score ≥ **Threshold** → the person is known
- The Threshold is set automatically during training at the point `FAR ≤ 0.1%`

---

## 🔐 Security System

### Encrypted storage (SecureStore)

```
Employee data (JSON) → Fernet Encrypt → SQLite BLOB
                                             ↓
                                        company.db
```

- **Fernet Encryption:** symmetric encryption using AES-128-CBC + HMAC
- **Encryption key:** generated automatically and stored in `secret.key` (or from the `IRIS_KEY` env variable)
- **Each employee:** their personal data + the embeddings are encrypted as a single BLOB

### Employee database (`company.db`)

```sql
-- Employees table
CREATE TABLE employees (
    emp_id TEXT PRIMARY KEY,
    blob   BLOB NOT NULL        -- data encrypted with Fernet
);

-- Access log
CREATE TABLE access_log (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      REAL,               -- Unix timestamp
    emp_id  TEXT,
    score   REAL,               -- Cosine similarity
    granted INTEGER,            -- 1=allowed, 0=denied
    reason  TEXT
);
```

### Attendance database (`attendance.db`)

```sql
CREATE TABLE attendance (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    emp_id    TEXT NOT NULL,
    emp_name  TEXT,
    check_in  TEXT NOT NULL,     -- "2024-01-15 09:30:00"
    check_out TEXT,              -- NULL if they haven't checked out yet
    status    TEXT DEFAULT 'IN'  -- 'IN' or 'OUT'
);
```

### Registration protection (Admin PIN)

- Registering a new employee requires **IRIS_ADMIN_PIN** (environment variable)
- The comparison is done with `hmac.compare_digest()` to prevent timing attacks
- If no PIN is set → any registration attempt is rejected

### Temporary lock system (Brute-force Protection)

| Parameter | Value |
|---------|--------|
| Maximum failed attempts | 5 |
| Monitoring window | 60 seconds |
| Lock duration | 120 seconds |

After 5 failed attempts within one minute → the system locks for two minutes.

---

## 🖥️ Graphical Interface (GUI)

### Design (`gui.py`)

The interface is built with **Tkinter** (Python's built-in library) and consists of:

```
┌────────────────────────────────────────────────────────────┐
│  🔐  IRISGATE                              2024-01-15 09:30 │
├──────────────────────────────┬─────────────────────────────┤
│                              │  [ 🔍 Verify ]               │
│                              │  [ ✅ Check-In ]             │
│      Live Camera Feed        │  [ 🚪 Check-Out ]            │
│   (640×480 with iris         │  [ ➕ Register ]             │
│    detection overlay)        │                             │
│                              │  ┌─ Identified Person ────┐ │
│                              │  │ ID:    EMP001          │ │
│                              │  │ Name:  Ahmed Mohamed   │ │
│                              │  │ Job:   Engineer        │ │
│                              │  │ Score: 0.892           │ │
│                              │  └────────────────────────┘ │
├──────────────────────────────┤                             │
│ Ready – waiting for iris…    │  ┌─ Today's Attendance ───┐ │
│                              │ │ID  Name  In    Out   St │ │
└──────────────────────────────┘ │001 Ahmed 09:30 —     IN │ │
                                 │002 Sara  08:45 17:00 OUT│ │
                                 └────────────────────────┘  │
                                 [ 🔄 Refresh Log ]           │
                                                             │
                                 ────────────────────────────┘
```

### Buttons and functions:

| Button | Function |
|------|---------|
| **🔍 Verify** | Captures 4 frames → recognizes the person → displays their details and match score |
| **✅ Check-In** | Recognizes the person → records their check-in in the attendance database |
| **🚪 Check-Out** | Recognizes the person → records their check-out (updates the record) |
| **➕ Register** | Opens a window to enter employee data → captures iris images → registers them |

### Frame capture mechanism:
1. The user presses a button
2. The camera captures **4 frames** 300ms apart
3. Each frame must pass the **quality check** (blur + brightness)
4. The frames are sent to the model in a **Background Thread** (so the interface doesn't hang)
5. The result appears in the Status Bar and the person data panel

---

## 🚪 Gate Control (Hardware Integration)

### Arduino Serial Communication

```python
make_door_callback(serial_port="COM3", baud=9600, open_cmd=b"OPEN\n")
```

- When an authorized person is recognized → the command `OPEN\n` is sent over **Serial** to the Arduino
- The Arduino receives the command and opens the electric lock (Solenoid/Relay)
- If no Arduino is connected → the command is printed in the terminal (Fallback)

### Required Arduino Code (example):
```cpp
void setup() {
    Serial.begin(9600);
    pinMode(RELAY_PIN, OUTPUT);
}

void loop() {
    if (Serial.available()) {
        String cmd = Serial.readStringUntil('\n');
        if (cmd == "OPEN") {
            digitalWrite(RELAY_PIN, HIGH);
            delay(3000);  // the door stays open for 3 seconds
            digitalWrite(RELAY_PIN, LOW);
        }
    }
}
```

---

## 📈 Evaluation Results

### Performance metrics on the test set (300 images, 100 identities)

| Metric | Value |
|---------|--------|
| **Accuracy** | 76.00% |
| **Macro Precision** | 84.35% |
| **Macro Recall** | 76.00% |
| **Macro F1-Score** | 79.12% |
| **EER (Equal Error Rate)** | 7.68% |
| **FAR @ 0.001** | 0.099% |
| **FRR @ 0.001** | 38.33% |
| **Latency (Mean)** | 5.33 ms |
| **Latency (P95)** | 6.28 ms |

### Interpretation of the results:
- **EER 7.68%**: means that at the equal error point, the false acceptance rate = the false rejection rate = 7.68%
- **FAR < 0.1%**: at the Threshold used, the probability of accepting a wrong person is less than 0.1%
- **Latency ~5ms**: the model is very fast — the rest of the time is spent on image processing and eye detection

---

## 📦 Exporting the Model for Deployment

### TorchScript
```bash
python iris_access.py export --model iris_model.pt
# → iris_model_scripted.pt (~4.2 MB)
```

### ONNX (optional)
```bash
python iris_access.py export --model iris_model.pt --onnx
# → iris_model.onnx
```

### Time budget (Latency Budget)

```
┌─────────────────────────┐
│  Total Budget: 1500ms   │
├─────────────────────────┤
│  Camera capture:  ~30ms │
│  Eye detection:  ~50ms  │
│  Quality check:   ~2ms  │
│  Iris segment:   ~10ms  │
│  Model inference: ~5ms  │
│  Scoring:         ~1ms  │
│  ─────────────────────  │
│  Total:         ~100ms  │  ✔ far less than 1.5 seconds
└─────────────────────────┘
```

---

## 🚀 How to Run

### 1. Installing the requirements
```bash
pip install -r requirements.txt
```

Required libraries:
| Library | Purpose |
|---------|-------|
| `opencv-python` | Image processing and camera |
| `mediapipe` | Face and eye landmark detection |
| `numpy` | Matrix operations |
| `pillow` | Converting images for display in tkinter |
| `torch` | PyTorch — running the model |
| `torchvision` | MobileNetV3 pretrained weights |
| `cryptography` | Fernet encryption |
| `pyserial` | Serial connection with Arduino |

### 2. Preparing the data
```bash
# unzip the data
unzip prepared_iris_data.zip -d prepared_iris_data
```

### 3. Training
```bash
python iris_access.py train --data prepared_iris_data/folders --epochs 30 --out iris_model.pt
```

### 4. Evaluation
```bash
python iris_access.py eval --data prepared_iris_data/folders/test --model iris_model.pt
```

### 5. Export for deployment
```bash
python iris_access.py export --model iris_model.pt --onnx
```

### 6. Running the graphical interface
```bash
set IRIS_ADMIN_PIN=12345
python gui.py --model iris_model.pt
```

### 7. Running without an interface (Headless / SSH)
```bash
export IRIS_ADMIN_PIN=12345
python main.py --model iris_model.pt --headless --serial /dev/ttyUSB0
```

---

## 🔧 Libraries and Technologies Used

| Technology | Use |
|---------|-----------|
| **Python 3.8+** | Core programming language |
| **PyTorch** | Deep learning framework — training and inference |
| **MobileNetV3-Small** | Backbone — feature extraction (Pretrained on ImageNet) |
| **ArcFace Loss** | A loss function specialized for learning distinctive embeddings |
| **OpenCV** | Image processing, HoughCircles, camera |
| **MediaPipe** | High-accuracy face and eye landmark detection |
| **Haar Cascades** | Fallback for face and eye detection without MediaPipe |
| **Tkinter** | Graphical interface (built into Python) |
| **SQLite** | Local databases (employees + attendance) |
| **Fernet (cryptography)** | Biometric data encryption |
| **TorchScript / ONNX** | Exporting the model for deployment on limited devices |
| **PySerial** | Serial connection with Arduino for gate control |

---

## 🏗️ Problems That Were Solved

### 1. Data Leakage — `iris_access.py`
**Problem:** `discover()` walked the entire `folders` and found `train/P_000`, `val/P_000`, `test/P_000` as 300 classes.
**Solution:** training reads only from `folders/train` and validation only from `folders/val`.

### 2. Iris image contamination — `eye_detect.py`
**Problem:** `cv2.circle()` drew on `frame` before cropping → the circles entered the model.
**Solution:** `eye_crop = frame[...].copy()` before any drawing.

### 3. Image dimension mismatch — `iris_segment.py`
**Problem:** the output was `(256, 64)` while IrisNet expects `(224, 224)`.
**Solution:** unifying the size to 224×224 with the same CLAHE.

### 4. Unnecessary delay — `main.py`
**Problem:** `time.sleep(0.25)` between each frame.
**Solution:** removed it — the speed is now governed only by the camera and the model.

### 5. No support for headless operation
**Problem:** `cv2.imshow()` fails on an RPi without a screen.
**Solution:** a `--headless` flag that stops all display calls.

---

*IRISGATE — Iris Recognition Access Control System*
*Built with PyTorch, OpenCV, MediaPipe, and ❤️*
