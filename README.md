# IRISGATE – Smart Gate Iris Recognition System

**In English:** IRISGATE is an iris-recognition access-control system for smart gates. It runs on a Raspberry Pi with a camera and an Arduino-driven door lock: a PyTorch model (IrisNet with an ArcFace head) identifies a person from a single eye image, a quality gate rejects blurred or badly lit frames before inference, and the door opens over serial when the match passes the threshold. The project includes a desktop GUI for verification, employee registration, check-in and check-out, a headless mode for running on the Pi over SSH, encrypted local storage for employee and attendance records, and the trained weights with an evaluation report. The dataset used for training, validation and testing is a 100-identity, 2,000-image subset of [CASIA-Iris-Thousand](http://www.cbsr.ia.ac.cn/china/Iris%20Databases%20CH.asp), published by the Center for Biometrics and Security Research (CASIA) and also available on [Kaggle](https://www.kaggle.com/datasets/sondosaabed/casia-iris-thousand). The full dataset contains 20,000 images; this project uses only 100 of its subjects. The subset is included under `data/`.

نظام ذكاء اصطناعي متكامل للتحقق من الهوية عبر **قزحية العين (Iris Recognition)** للتحكم في البوابات الذكية، مصمم للعمل على أجهزة **Raspberry Pi** مع كاميرا ومتحكم **Arduino**، ومزود بواجهة رسومية (GUI) ونظام تسجيل حضور وانصراف.

---

## 📁 هيكل المشروع

```text
IRISGATE/
├── camera.py                        # التحكم في الكاميرا (التقاط، تهيئة، إغلاق)
├── eye_detect.py                    # اكتشاف العين وتحديد القزحية (MediaPipe + Haar + HoughCircles)
├── iris_segment.py                  # فحص جودة الصورة (Blur / Brightness) والمعالجة المسبقة (224×224)
├── iris_access.py                   # الموديل (IrisNet + ArcFace)، التدريب، التقييم، التصدير، والتخزين المشفر
├── main.py                          # حلقة التشغيل المباشر (GUI / Headless + Serial)
├── gui.py                           # الواجهة الرسومية الكاملة (فحص، إضافة، دخول/خروج، سجل الحضور)
├── requirements.txt                 # المكتبات المطلوبة
├── run_gui.bat / run_gui.sh         # تشغيل الواجهة بضغطة واحدة (Windows / Linux)
├── iris_model.pt                    # الموديل المدرب (PyTorch Checkpoint)
├── iris_model_scripted.pt           # نسخة TorchScript الجاهزة للنشر
├── iris_model_eval_report.json      # تقرير التقييم على مجموعة الاختبار
├── iris_model_confusion_matrix.npy  # مصفوفة الارتباك (100×100)
├── data/                            # بيانات التدريب والتحقق والاختبار (CASIA-Iris-Thousand)
│   ├── folders/train|val|test/      # 1400 / 300 / 300 صورة (100 هوية)
│   ├── arrays/                      # X_train / X_val / X_test و y_* بصيغة .npy
│   └── label_mapping.csv            # ربط person_id بالـ label
├── PROJECT_DOCUMENTATION.md         # التوثيق الفني المفصل للمشروع
├── CHANGELOG_IMPROVEMENTS.md        # سجل التحسينات على النسخة الأصلية
└── README.md                        # هذا الملف
```

> **بيانات التدريب:** موجودة في فولدر `data/` جوه الريبو (2000 صورة JPG لـ100 هوية: 1400 تدريب / 300 تحقق / 300 اختبار، مع الـarrays و`label_mapping.csv`).
>
> **المصدر:** [CASIA-Iris-Thousand](http://www.cbsr.ia.ac.cn/china/Iris%20Databases%20CH.asp) من CASIA / Center for Biometrics and Security Research، ومتاح كذلك على [Kaggle](https://www.kaggle.com/datasets/sondosaabed/casia-iris-thousand). الداتاسيت الكامل فيه 20,000 صورة؛ المشروع هنا استخدم 100 شخص بس منهم (2000 صورة).

> **ملاحظة:** الملفات التالية يتم إنشاؤها تلقائياً عند أول تشغيل ولا تُرفق في الحزمة:
> - `company.db` (قاعدة بيانات الموظفين المشفرة)
> - `attendance.db` (قاعدة بيانات الحضور والانصراف)
> - `secret.key` (مفتاح التشفير Fernet)

---

## ⚙️ التثبيت

```bash
pip install -r requirements.txt
```

---

## 🚀 طريقة التشغيل

### 1. تشغيل الواجهة الرسومية (GUI) — الموصى به

يمكنك التشغيل مباشرة بضغطة واحدة:
- **Windows:** اضغط مرتين على `run_gui.bat`
- **Linux / Raspberry Pi:** شغّل `./run_gui.sh`

أو يدوياً من الطرفية:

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

**مميزات الواجهة (`gui.py`):**
- **Verify (فحص):** التعرف على الشخص وعرض بياناته.
- **Check-In (دخول):** تسجيل دخول الموظف في قاعدة بيانات الحضور (`attendance.db`).
- **Check-Out (خروج):** تسجيل خروج الموظف وتحديث حالته.
- **Register (إضافة):** تسجيل موظف جديد (يتطلب `IRIS_ADMIN_PIN`).
- **تحديد القزحية المباشر:** رسم دائرة القزحية الفعلية ومركز البؤبؤ على بث الكاميرا.

### 2. التشغيل من الطرفية (CLI / Headless على Raspberry Pi)

```bash
# وضع عادي مع نافذة عرض
python main.py --model iris_model.pt

# وضع بدون شاشة (SSH / Raspberry Pi) مع Arduino
python main.py --model iris_model.pt --headless --serial /dev/ttyUSB0
```

---

## 🧠 التدريب والتقييم والتصدير

### البيانات

البيانات جاهزة في فولدر `data/` ومش محتاجة فك ضغط:

```text
data/
├── folders/train/   # 1400 صورة تدريب
├── folders/val/     # 300 صورة تحقق
├── folders/test/    # 300 صورة اختبار
├── arrays/          # X_train.npy, X_val.npy, X_test.npy, y_train.npy, y_val.npy, y_test.npy
└── label_mapping.csv
```

### التدريب (Train)

```bash
python iris_access.py train --data data/folders --epochs 30 --out iris_model.pt
```

### التقييم (Evaluate على Test Set)

```bash
python iris_access.py eval --data data/folders/test --model iris_model.pt
```

### التصدير للنشر (TorchScript / ONNX)

```bash
python iris_access.py export --model iris_model.pt --onnx
```

---

## 📊 نتائج التقييم الحالية (`iris_model_eval_report.json`)

| المقياس | القيمة |
|---------|--------|
| **Test Images / Identities** | 300 صورة / 100 هوية |
| **Accuracy (1-NN)** | 92.33% |
| **Macro Precision** | 96.50% |
| **Macro Recall** | 92.33% |
| **Macro F1-Score** | 93.91% |
| **EER (Equal Error Rate)** | 4.29% |
| **FAR @ 0.001** | 0.092% |
| **FRR @ 0.001** | 14.67% |
| **Inference Latency (Mean / P95)** | 8.07 ms / 12.63 ms |

---

## 🔐 ملاحظات أمنية

- مفاتيح التشفير وقواعد البيانات (`secret.key`, `company.db`, `attendance.db`) مش مرفوعة على الريبو وبتتولد محلياً عند أول تشغيل.
- الـPIN الإداري بيتقرأ من متغير البيئة `IRIS_ADMIN_PIN` ومش مخزّن في الكود.

---

للمزيد من التفاصيل حول البنية البرمجية، الخوارزميات، والأمان، راجع ملف [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md).
