# IRISGATE – Smart Gate Iris Recognition System

**In English:** IRISGATE is an iris-recognition access-control system for smart gates. It runs on a Raspberry Pi with a camera and an Arduino-driven door lock: a PyTorch model (IrisNet with an ArcFace head) identifies a person from a single eye image, a quality gate rejects blurred or badly lit frames before inference, and the door opens over serial when the match passes the threshold. The project includes a desktop GUI for verification, employee registration, check-in and check-out, a headless mode for running on the Pi over SSH, encrypted local storage for employee and attendance records, and the trained weights with an evaluation report. The training dataset itself is not part of this repository.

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
├── PROJECT_DOCUMENTATION.md         # التوثيق الفني المفصل للمشروع
├── CHANGELOG_IMPROVEMENTS.md        # سجل التحسينات على النسخة الأصلية
└── README.md                        # هذا الملف
```

> **بيانات التدريب مش مرفوعة:** ملف `prepared_iris_data.zip` (حوالي 42 ميجا، 1400 صورة تدريب / 300 تحقق / 300 اختبار) مش موجود في الريبو. لو محتاج تعيد التدريب أو التقييم، حط الملف جنب المشروع بنفس الاسم وفك ضغطه زي ما هو موضح تحت.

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

### فك ضغط البيانات (عند الحاجة لإعادة التدريب أو التقييم)

الملف مش مرفوع في الريبو؛ نزّله في فولدر المشروع الأول، وبعدها:

```bash
# Linux / macOS
unzip prepared_iris_data.zip -d prepared_iris_data

# Windows (PowerShell)
Expand-Archive prepared_iris_data.zip -DestinationPath prepared_iris_data
```

### التدريب (Train)

```bash
python iris_access.py train --data prepared_iris_data/folders --epochs 30 --out iris_model.pt
```

### التقييم (Evaluate على Test Set)

```bash
python iris_access.py eval --data prepared_iris_data/folders/test --model iris_model.pt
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
