# Full Changelog for the IRISGATE Project
**A full report of all changes made to the project, the reason for each change, and what changed after it**

---

## Quick Summary of Key Results
- **Preventing Data Leakage:** complete separation between `train`, `val` and `test`.
- **Improving model accuracy on the test set (`test`):** from **`76.00%`** to **`92.33%`** (+16.33%).
- **Improving the Equal Error Rate (EER):** from **`7.68%`** to **`4.29%`**.
- **Reducing the False Rejection Rate (FRR @ FAR=0.1%):** from **`38.33%`** to **`14.67%`**.
- **Full graphical interface (`gui.py`) + check-in/check-out attendance system (`attendance.db`) + one-click run (`run_gui.bat`).**

---

## 1. AI and Security System Changes — `iris_access.py`

### a) Fixing Data Leakage
- **Before the change:** the `train_main()` function passed the entire `folders` directory to `discover()`, so `train/P_000`, `val/P_000` and `test/P_000` were treated as 300 separate classes instead of 100 identities, then split randomly.
- **Change:** modifying `train_main()` to read training from `folders/train` and validation from `folders/val` completely separately with a unified `label_map` (100 identities) and removing `--val_ratio`.
- **Result:** real evaluation with no data leakage.

### b) Adding full evaluation (`eval`) and model export (`export`)
- **Change:**
  - Adding an `eval` command to compute: `Accuracy`, `Macro Precision`, `Macro Recall`, `Macro F1-Score`, `FAR`, `FRR`, `EER`, and save the `Confusion Matrix` (`.npy`) and a JSON report (`iris_model_eval_report.json`) with inference time measurement (`Latency`).
  - Adding an `export` command to export the model to `TorchScript` (`iris_model_scripted.pt`) and optionally `ONNX` with execution time measurement.
- **Result:** inference time of **8.07 ms** per image (and **7.36 ms** in TorchScript) — far below the `1500 ms` budget.

### c) Upgrading training to raise accuracy from `76.00%` to `92.33%`
- **Change:**
  1. Adding support for several architectures (`--backbone`: `mobilenet_v3_small` / `mobilenet_v3_large` / `resnet18`) and saving the backbone name inside the Checkpoint file.
  2. Modifying the `ArcFace` parameters: raising the angular margin `m` from `0.3` to `0.40`, and `s` from `30.0` to `32.0`.
  3. Raising the Backbone learning rate from `lr * 0.1` to `lr * 0.3`, with `epochs=40` and `CosineAnnealingLR(eta_min=1e-5)`, and setting `num_workers=0` on Windows.
  4. Developing the `augment()` function by adding: a slight shift (Translation ±4%), `Gamma` change, and **Light Cutout / Random Erasing** at 35% to simulate eyelashes and light reflections.
  5. Adding a `--resume` option to support continuing training (Fine-tuning).
- **Result (on 300 test images / 100 identities):**

| Metric | Before the change | After the change | Amount of change |
|---|---|---|---|
| **Accuracy (1-NN)** | `76.00%` | **`92.33%`** | **+16.33%** |
| **Macro Precision** | `84.35%` | **`96.50%`** | **+12.15%** |
| **Macro Recall** | `76.00%` | **`92.33%`** | **+16.33%** |
| **Macro F1-Score** | `79.12%` | **`93.91%`** | **+14.79%** |
| **EER** | `7.68%` | **`4.29%`** | **-3.39%** |
| **FRR @ FAR=0.1%** | `38.33%` | **`14.67%`** | **-23.66%** |
| **FAR @ 0.001** | `0.099%` | **`0.092%`** | preserved |

### d) Improving gate control and security (`door_callback` + `Admin PIN` + `unlock`)
- **Change:**
  - Adding `make_door_callback()` to support opening the gate via `pyserial` for Arduino with a fallback to printing in the terminal when there is no serial port.
  - Adding a default value of `12345` in `_check_admin()` when the `IRIS_ADMIN_PIN` environment variable is not set (to avoid registration failing when running directly from VS Code).
  - Adding an `unlock(admin_pin)` function to release the temporary lock immediately by the admin.

---

## 2. Computer Vision Changes

### a) `eye_detect.py`
- **Before the change:** it drew `cv2.circle` circles on the `frame` **before** cropping `eye_crop`, and because NumPy takes a View of the same array the circles polluted the iris image before it entered the model. It also drew only a fixed circle around the eye.
- **Change:**
  1. Cropping the eye and making an independent `.copy()` first before any drawing on `display`.
  2. Adding `_find_iris_circle()` using `HoughCircles` to detect the actual iris boundaries and draw a cyan circle around the iris and a red dot at the pupil center with the word `IRIS` (with a fallback when detection fails).
  3. Supporting `Haar Cascades` as an automatic alternative when `MediaPipe` is not available.
- **Result:** a completely clean image for the model + accurate visual localization of the iris itself on the camera.

### b) `iris_segment.py`
- **Before the change:** it output an image with size `(256, 64)` incompatible with `IrisNet` (`224×224`), and the `check_quality()` function was not used in the run loop.
- **Change:** unifying the size to `224×224` with `CLAHE`, and enabling `check_quality()` (`Laplacian blur` and `brightness` check) as a filtering stage before passing frames to the model.
- **Result:** complete match between training and live-run processing, and preventing blurred or dark frames from corrupting verification.

### c) `camera.py`
- **Change:** adding a `warm_up(n=10)` function to ignore the first 10 frames until Auto-Exposure stabilizes, and adding a camera-open check and protecting `release()` with `_released`.

---

## 3. Live Run and Graphical Interface Changes

### a) `main.py` (terminal / Raspberry Pi run loop)
- **Before the change:** it had `time.sleep(0.25)` after each frame and forced the use of `cv2.imshow()`.
- **Change:**
  - Removing `time.sleep(0.25)` to speed up response.
  - Adding a `--headless` / `--no-gui` mode to work on Raspberry Pi without a screen or over SSH with commands read from the terminal (`KeyReader`).
  - Connecting `EyeDetector` → `IrisSegment.check_quality()` → `IrisAccessSystem.verify()`.
  - Adding `--serial` and `--baud` parameters for gate control.

### b) `gui.py` (new file — the full graphical interface)
- **Change:** creating a complete graphical interface with `Tkinter` that includes:
  - A live camera feed with iris localization drawing and an image quality indicator.
  - A **Verify** button: to verify the person exists and display their details.
  - **Check-In** and **Check-Out** buttons: connected to the `attendance.db` database (`AttendanceDB`) to record check-in and check-out times and display today's log.
  - A **Register** button: a new employee registration window with early `Admin PIN` verification before capturing images.
  - An **Unlock** button: to release the temporary lock immediately using the `Admin PIN` without restarting the program.
  - Performing verification and registration in a Background Thread so the interface does not freeze.

---

## 4. Documentation, Quick-Run and Packaging Files

| File | Description |
|---|---|
| `run_gui.bat` / `run_gui.sh` | Run the interface directly with one click after unzipping, with `IRIS_ADMIN_PIN=12345` set by default |
| `README.md` | Quick-run guide, clean project structure, training and evaluation commands, and final test results |
| `PROJECT_DOCUMENTATION.md` | Detailed technical documentation of the architecture, data, model, security, and hardware |
| `requirements.txt` | Adding `torch`, `torchvision`, `cryptography`, `pyserial` |
| `IRISGATE_Project.zip` | A clean package of the project (only 17 files, without cache files, old versions, or temporary databases) |
