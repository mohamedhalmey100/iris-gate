# IRISGATE – نظام التحقق من الهوية عبر قزحية العين
## Smart Gate Iris Recognition Access Control System

---

## 📋 نظرة عامة على المشروع

**IRISGATE** هو نظام ذكاء اصطناعي متكامل للتحقق من هوية الأشخاص عن طريق **بصمة قزحية العين (Iris Recognition)** والتحكم في فتح وإغلاق البوابات الذكية. النظام مصمم للعمل على أجهزة **Raspberry Pi** مع كاميرا عادية ومتحكم **Arduino** لفتح الباب.

### المميزات الرئيسية:
- 🔍 التعرف على الهوية بدقة عبر قزحية العين
- 🎥 بث مباشر من الكاميرا مع تحديد القزحية في الوقت الحقيقي
- 🖥️ واجهة رسومية (GUI) كاملة للتحكم
- ✅ نظام تسجيل حضور وانصراف (Check-In / Check-Out)
- ➕ تسجيل موظفين جدد مع حماية بـ Admin PIN
- 🔐 تخزين مشفر للبيانات البيومترية (Fernet encryption)
- 🚪 تحكم في البوابة عبر Arduino (Serial Communication)
- 📊 تقييم شامل للموديل مع كل المقاييس

---

## 📁 هيكل الملفات

```
iris/
├── camera.py              ← التحكم في الكاميرا
├── eye_detect.py           ← اكتشاف العين وتحديد القزحية (MediaPipe + Haar)
├── iris_segment.py         ← فحص جودة الصورة + المعالجة المسبقة
├── iris_access.py          ← الموديل + التدريب + التقييم + نظام الأمان
├── main.py                 ← حلقة التشغيل المباشر (Terminal/CLI)
├── gui.py                  ← الواجهة الرسومية (Tkinter GUI)
├── requirements.txt        ← المكتبات المطلوبة
├── iris_model.pt           ← الموديل المدرب (Checkpoint)
├── iris_model_scripted.pt  ← نسخة TorchScript للنشر
├── company.db              ← قاعدة بيانات الموظفين المشفرة
├── attendance.db           ← قاعدة بيانات الحضور والانصراف
├── secret.key              ← مفتاح التشفير (Fernet)
└── data/                   ← بيانات التدريب والتحقق والاختبار (مرفوعة في الريبو)
```

---

## 📊 البيانات (Dataset)

### المصدر
تم استخدام بيانات صور قزحية العين من مجموعة بيانات متخصصة تحتوي على صور عالية الجودة للقزحية. البيانات محضرة مسبقاً ومقسمة بشكل سليم لمنع تسريب البيانات (Data Leakage).

الداتاسيت هو **CASIA-Iris-Thousand** من CASIA / Center for Biometrics and Security Research ([الموقع الرسمي](http://www.cbsr.ia.ac.cn/china/Iris%20Databases%20CH.asp))، ومتاح كذلك على [Kaggle](https://www.kaggle.com/datasets/sondosaabed/casia-iris-thousand). الداتاسيت الكامل فيه 20,000 صورة؛ المشروع هنا استخدم subset منه فيه 100 شخص بس (2000 صورة)، وهو الموجود في فولدر `data/`.

### التقسيم
البيانات مقسمة إلى 3 مجموعات منفصلة:

| المجموعة | عدد الصور | الغرض |
|----------|-----------|-------|
| **Train** | 1,400 صورة | تدريب الموديل |
| **Validation** | 300 صورة | مراقبة الأداء أثناء التدريب |
| **Test** | 300 صورة | التقييم النهائي (لا يُستخدم في التدريب أبداً) |

- **عدد الهويات:** 100 شخص (`P_000` إلى `P_099`)
- **كل شخص:** ~14 صورة تدريب + 3 صور تحقق + 3 صور اختبار
- **التقسيم:** بالصور وليس بالأشخاص — نفس الـ 100 شخص موجودين في كل المجموعات لكن بصور مختلفة

### هيكل البيانات
```
data/
├── folders/
│   ├── train/          ← 100 مجلد (P_000..P_099) × ~14 صورة
│   ├── val/            ← 100 مجلد × 3 صور
│   └── test/           ← 100 مجلد × 3 صور
├── arrays/
│   ├── X_train.npy     ← مصفوفات NumPy للصور
│   ├── y_train.npy     ← التصنيفات
│   ├── X_val.npy
│   ├── y_val.npy
│   ├── X_test.npy
│   └── y_test.npy
└── label_mapping.csv   ← خريطة ربط الهويات بالأرقام
```

### لماذا هذا التقسيم مهم؟
في النسخة الأصلية كان الكود بيقرأ مجلد `folders` بالكامل فيلاقي `train/P_000`, `val/P_000`, `test/P_000` كـ **3 كلاسات مختلفة** (300 بدل 100)! ده كان بيعمل **Data Leakage** — الموديل بيشوف صور نفس الشخص في التدريب والاختبار. تم إصلاح ده بحيث التدريب يقرأ من `folders/train` فقط والتحقق من `folders/val` فقط.

---

## 🧠 الموديل (Model Architecture)

### البنية: IrisNet

الموديل مبني على **MobileNetV3-Small** كـ backbone مع رأس مخصص لاستخراج بصمات القزحية:

```
Input Image (224×224×3)
        │
        ▼
┌─────────────────────┐
│   MobileNetV3-Small  │  ← Pretrained on ImageNet
│   (Features)         │  ← Fine-tuned لصور القزحية
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│  AdaptiveAvgPool2d   │  ← تحويل أي حجم → 1×1
│       (1×1)          │
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│   Embedding Head     │
│  ├─ Flatten          │
│  ├─ Dropout(0.2)     │  ← لمنع Overfitting
│  ├─ Linear(576→128)  │  ← تقليل الأبعاد
│  └─ BatchNorm1d(128) │
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│   L2 Normalize       │  ← تطبيع الـ embedding على وحدة الكرة
└─────────────────────┘
        │
        ▼
   128-d Embedding       ← بصمة القزحية الرقمية
```

### ليه MobileNetV3-Small؟
- **خفيف وسريع:** ~2.5 مليون باراميتر فقط — مناسب لـ Raspberry Pi
- **متدرب مسبقاً:** بيستفيد من features الـ ImageNet لتعلم أفضل بداتا قليلة
- **كفاءة عالية:** تصميم NAS-optimized مع Squeeze-and-Excitation blocks
- **زمن استنتاج:** ~5ms على CPU عادي (أقل بكتير من ميزانية 1.5 ثانية)

### دالة الخسارة: ArcFace

بدل Cross-Entropy العادية، تم استخدام **ArcFace Loss** لتدريب الموديل:

$$L_{ArcFace} = -\log \frac{e^{s \cdot \cos(\theta_{y_i} + m)}}{e^{s \cdot \cos(\theta_{y_i} + m)} + \sum_{j \neq y_i} e^{s \cdot \cos \theta_j}}$$

| المعامل | القيمة | الوظيفة |
|---------|--------|---------|
| `s` (scale) | 30.0 | تكبير الـ logits لتسريع التدريب |
| `m` (margin) | 0.3 | هامش زاوي بين الكلاسات للفصل الأفضل |
| `EMB_DIM` | 128 | بُعد بصمة القزحية |

**ليه ArcFace؟** لأنها بتجبر الموديل يعمل embeddings متباعدة بين الأشخاص المختلفين ومتقاربة لنفس الشخص — وده بالظبط اللي محتاجينه في التحقق من الهوية.

### معاملات التدريب

| المعامل | القيمة |
|---------|--------|
| Optimizer | AdamW (weight_decay=1e-4) |
| Learning Rate | backbone: 1e-4, head: 1e-3 |
| Scheduler | CosineAnnealingLR |
| Batch Size | 64 |
| Epochs | 30 |
| Augmentation | Rotation (±10°), Scale (0.95-1.05), Brightness, Gaussian Blur |

---

## 🔄 خط أنابيب المعالجة (Processing Pipeline)

### 1. التقاط الصورة (`camera.py`)

```python
class Camera:
    def __init__(self, cam_id=0, width=1280, height=720)
    def warm_up(self, n=10)    # تجاهل أول 10 فريمات (auto-exposure)
    def get_frame(self)         # قراءة فريم من الكاميرا
    def release(self)           # تحرير الكاميرا
```

### 2. اكتشاف العين (`eye_detect.py`)

بيستخدم **طريقتين** حسب المتاح:

**الطريقة الأساسية — MediaPipe FaceMesh:**
- بيستخدم 468+ landmark للوجه
- Landmark رقم **468** = مركز القزحية اليمنى
- بيعمل crop 120×120 بكسل حوالين المركز

**الطريقة البديلة — Haar Cascades:**
- لو MediaPipe مش متاح (مثلاً على Raspberry Pi قديم)
- بيستخدم `haarcascade_frontalface_default` + `haarcascade_eye`
- أقل دقة لكنه أخف

**تحديد القزحية على الشاشة:**
بعد قص العين، بيستخدم **HoughCircles** لاكتشاف حدود القزحية الفعلية ويرسمها:
- دايرة سيان حوالين حدود القزحية
- نقطة حمراء في مركز البؤبؤ
- كلمة "IRIS" فوق الدايرة

**إصلاح مهم:** في النسخة الأصلية، `cv2.circle()` كان بيرسم على الـ `frame` **قبل** قص `eye_crop`. لأن NumPy slicing بيرجع view (مش copy)، الدوائر كانت بتلوث صورة القزحية قبل ما تدخل الموديل! تم إصلاح ده بـ `.copy()` قبل أي رسم.

### 3. فحص الجودة (`iris_segment.py`)

```python
class IrisSegment:
    def check_quality(self, eye_crop)  → (ok: bool, reason: str)
    def process(self, eye_crop)        → 224×224 grayscale uint8
```

**فحص الجودة بيتحقق من:**

| الفحص | المعيار | الهدف |
|-------|---------|-------|
| **Blur Score** | Laplacian variance ≥ 30 | رفض الصور المهزوزة |
| **Brightness** | 40 ≤ mean ≤ 220 | رفض الصور المظلمة أو المبيضة |

**المعالجة المسبقة:**
1. تحويل لـ Grayscale
2. Gaussian Blur (5×5) — تنعيم
3. CLAHE (Contrast Limited Adaptive Histogram Equalization) — تحسين التباين المحلي
4. Resize إلى 224×224

### 4. استخراج القزحية وتحويلها لـ Tensor (`iris_access.py`)

```
صورة خام → segment_iris() → 224×224 grayscale
                                    ↓
                            gray_to_tensor()
                                    ↓
                     Stack 3 channels → /255 → ImageNet normalize
                                    ↓
                     Tensor [3, 224, 224] → IrisNet → 128-d embedding
```

**تطبيع ImageNet:**
```python
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]
```

**`segment_iris()` بتعمل:**
1. تحويل لـ Grayscale
2. Gaussian Blur (7×7)
3. HoughCircles لاكتشاف دايرة القزحية
4. قص حسب الدايرة المكتشفة
5. Resize إلى 224×224
6. CLAHE للتباين
7. لو ما لقاش دايرة → fallback: قص من المنتصف

### 5. المقارنة والتحقق

```
Embedding (128-d) × Stored Embeddings → Cosine Similarity → Score ≥ Threshold?
                                                                    ↓
                                                            ✔ Granted / ✘ Denied
```

- **Cosine Similarity** بين الـ embedding الحالي وكل الـ embeddings المخزنة
- لو أعلى score ≥ **Threshold** → الشخص معروف
- الـ Threshold بيتحدد تلقائياً أثناء التدريب عند نقطة `FAR ≤ 0.1%`

---

## 🔐 نظام الأمان

### التخزين المشفر (SecureStore)

```
بيانات الموظف (JSON) → Fernet Encrypt → SQLite BLOB
                                             ↓
                                        company.db
```

- **Fernet Encryption:** تشفير symmetric باستخدام AES-128-CBC + HMAC
- **مفتاح التشفير:** يتولد تلقائياً ويتخزن في `secret.key` (أو من env variable `IRIS_KEY`)
- **كل موظف:** بياناته الشخصية + الـ embeddings مشفرة كـ BLOB واحد

### قاعدة بيانات الموظفين (`company.db`)

```sql
-- جدول الموظفين
CREATE TABLE employees (
    emp_id TEXT PRIMARY KEY,
    blob   BLOB NOT NULL        -- بيانات مشفرة بـ Fernet
);

-- سجل الوصول
CREATE TABLE access_log (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      REAL,               -- Unix timestamp
    emp_id  TEXT,
    score   REAL,               -- Cosine similarity
    granted INTEGER,            -- 1=مسموح, 0=مرفوض
    reason  TEXT
);
```

### قاعدة بيانات الحضور (`attendance.db`)

```sql
CREATE TABLE attendance (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    emp_id    TEXT NOT NULL,
    emp_name  TEXT,
    check_in  TEXT NOT NULL,     -- "2024-01-15 09:30:00"
    check_out TEXT,              -- NULL لو لسه ما خرجش
    status    TEXT DEFAULT 'IN'  -- 'IN' أو 'OUT'
);
```

### حماية التسجيل (Admin PIN)

- تسجيل موظف جديد يتطلب **IRIS_ADMIN_PIN** (متغير بيئة)
- المقارنة تتم بـ `hmac.compare_digest()` لمنع timing attacks
- لو مفيش PIN متعرف → أي محاولة تسجيل بترفض

### نظام القفل المؤقت (Brute-force Protection)

| المعامل | القيمة |
|---------|--------|
| الحد الأقصى للمحاولات الفاشلة | 5 |
| نافذة المراقبة | 60 ثانية |
| مدة القفل | 120 ثانية |

بعد 5 محاولات فاشلة خلال دقيقة واحدة → النظام بيتقفل لمدة دقيقتين.

---

## 🖥️ الواجهة الرسومية (GUI)

### التصميم (`gui.py`)

الواجهة مبنية بـ **Tkinter** (مكتبة بايثون المدمجة) وبتتكون من:

```
┌────────────────────────────────────────────────────────────┐
│  🔐  IRISGATE                              2024-01-15 09:30 │
├──────────────────────────────┬─────────────────────────────┤
│                              │  [ 🔍 Verify  (فحص)      ] │
│                              │  [ ✅ Check-In (دخول)     ] │
│       Live Camera Feed       │  [ 🚪 Check-Out (خروج)    ] │
│    (640×480 with iris        │  [ ➕ Register (إضافة)     ] │
│     detection overlay)       │                             │
│                              │  ┌─ Identified Person ─────┐│
│                              │  │ ID:    EMP001           ││
│                              │  │ Name:  أحمد محمد        ││
│                              │  │ Job:   مهندس            ││
│                              │  │ Score: 0.892            ││
│                              │  └─────────────────────────┘│
├──────────────────────────────┤                             │
│ Ready – waiting for iris…    │  ┌─ Today's Attendance ────┐│
│                              │  │ ID  Name  In   Out  St  ││
└──────────────────────────────┘  │ 001 أحمد  09:30  —  IN  ││
                                  │ 002 سارة  08:45 17:00 OUT││
                                  └─────────────────────────┘│
                                  [ 🔄 Refresh Log ]         │
                                  └─────────────────────────┘
```

### الأزرار والوظائف:

| الزر | الوظيفة |
|------|---------|
| **🔍 Verify** | يلتقط 4 فريمات → يتعرف على الشخص → يعرض بياناته ونسبة التطابق |
| **✅ Check-In** | يتعرف على الشخص → يسجل دخوله في قاعدة بيانات الحضور |
| **🚪 Check-Out** | يتعرف على الشخص → يسجل خروجه (يحدّث السجل) |
| **➕ Register** | يفتح نافذة لإدخال بيانات الموظف → يلتقط صور القزحية → يسجله |

### آلية التقاط الفريمات:
1. المستخدم يضغط زر
2. الكاميرا بتلتقط **4 فريمات** بفاصل 300ms
3. كل فريم لازم يعدي **فحص الجودة** (blur + brightness)
4. الفريمات بتتبعت للموديل في **Background Thread** (عشان الواجهة ما تتعلقش)
5. النتيجة بتظهر في الـ Status Bar وبانل بيانات الشخص

---

## 🚪 التحكم في البوابة (Hardware Integration)

### Arduino Serial Communication

```python
make_door_callback(serial_port="COM3", baud=9600, open_cmd=b"OPEN\n")
```

- لما شخص مصرح يتعرف عليه → بيتبعت أمر `OPEN\n` عبر **Serial** للأردوينو
- الأردوينو بيستقبل الأمر ويفتح القفل الكهربائي (Solenoid/Relay)
- لو مفيش أردوينو متصل → بيطبع الأمر في الطرفية (Fallback)

### Arduino Code المطلوب (مثال):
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
            delay(3000);  // الباب مفتوح 3 ثواني
            digitalWrite(RELAY_PIN, LOW);
        }
    }
}
```

---

## 📈 نتائج التقييم

### مقاييس الأداء على مجموعة الاختبار (300 صورة، 100 هوية)

| المقياس | القيمة |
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

### تفسير النتائج:
- **EER 7.68%**: يعني عند نقطة التوازن، معدل القبول الخاطئ = معدل الرفض الخاطئ = 7.68%
- **FAR < 0.1%**: عند الـ Threshold المستخدم، احتمال قبول شخص غلط أقل من 0.1%
- **Latency ~5ms**: الموديل سريع جداً — بقية الوقت بيتصرف في معالجة الصورة واكتشاف العين

---

## 📦 تصدير الموديل للنشر

### TorchScript
```bash
python iris_access.py export --model iris_model.pt
# → iris_model_scripted.pt (~4.2 MB)
```

### ONNX (اختياري)
```bash
python iris_access.py export --model iris_model.pt --onnx
# → iris_model.onnx
```

### ميزانية الوقت (Latency Budget)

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
│  Total:         ~100ms  │  ✔ أقل بكتير من 1.5 ثانية
└─────────────────────────┘
```

---

## 🚀 طريقة التشغيل

### 1. تثبيت المتطلبات
```bash
pip install -r requirements.txt
```

المكتبات المطلوبة:
| المكتبة | الغرض |
|---------|-------|
| `opencv-python` | معالجة الصور والكاميرا |
| `mediapipe` | اكتشاف landmarks الوجه والعين |
| `numpy` | عمليات المصفوفات |
| `pillow` | تحويل الصور لعرضها في tkinter |
| `torch` | PyTorch — تشغيل الموديل |
| `torchvision` | MobileNetV3 pretrained weights |
| `cryptography` | تشفير Fernet |
| `pyserial` | اتصال Serial مع Arduino |

### 2. تجهيز البيانات

البيانات جاهزة في فولدر `data/` جوه الريبو ومش محتاجة فك ضغط.

### 3. التدريب
```bash
python iris_access.py train --data data/folders --epochs 30 --out iris_model.pt
```

### 4. التقييم
```bash
python iris_access.py eval --data data/folders/test --model iris_model.pt
```

### 5. تصدير للنشر
```bash
python iris_access.py export --model iris_model.pt --onnx
```

### 6. تشغيل الواجهة الرسومية
```bash
set IRIS_ADMIN_PIN=12345
python gui.py --model iris_model.pt
```

### 7. تشغيل بدون واجهة (Headless / SSH)
```bash
export IRIS_ADMIN_PIN=12345
python main.py --model iris_model.pt --headless --serial /dev/ttyUSB0
```

---

## 🔧 المكتبات والتقنيات المستخدمة

| التقنية | الاستخدام |
|---------|-----------|
| **Python 3.8+** | لغة البرمجة الأساسية |
| **PyTorch** | إطار التعلم العميق — تدريب واستنتاج |
| **MobileNetV3-Small** | Backbone — استخراج الميزات (Pretrained on ImageNet) |
| **ArcFace Loss** | دالة خسارة متخصصة لتعلم embeddings متميزة |
| **OpenCV** | معالجة الصور، HoughCircles، الكاميرا |
| **MediaPipe** | اكتشاف landmarks الوجه والعين بدقة عالية |
| **Haar Cascades** | Fallback لاكتشاف الوجه والعين بدون MediaPipe |
| **Tkinter** | الواجهة الرسومية (مدمجة مع Python) |
| **SQLite** | قواعد البيانات المحلية (employees + attendance) |
| **Fernet (cryptography)** | تشفير البيانات البيومترية |
| **TorchScript / ONNX** | تصدير الموديل للنشر على أجهزة محدودة |
| **PySerial** | اتصال Serial مع Arduino للتحكم في البوابة |

---

## 🏗️ المشاكل اللي تم حلها

### 1. Data Leakage (تسريب البيانات) — `iris_access.py`
**المشكلة:** `discover()` كان بيمشي على `folders` بالكامل فيلاقي `train/P_000`, `val/P_000`, `test/P_000` كـ 300 كلاس.
**الحل:** التدريب يقرأ من `folders/train` فقط والتحقق من `folders/val` فقط.

### 2. تلوث صورة القزحية — `eye_detect.py`
**المشكلة:** `cv2.circle()` كان بيرسم على `frame` قبل القص → الدوائر بتدخل الموديل.
**الحل:** `eye_crop = frame[...].copy()` قبل أي رسم.

### 3. تعارض أبعاد الصورة — `iris_segment.py`
**المشكلة:** المخرج كان `(256, 64)` بينما IrisNet يتوقع `(224, 224)`.
**الحل:** توحيد المقاس على 224×224 مع نفس CLAHE.

### 4. تأخير غير ضروري — `main.py`
**المشكلة:** `time.sleep(0.25)` بين كل فريم.
**الحل:** إزالته — السرعة الآن محكومة بالكاميرا والموديل فقط.

### 5. عدم دعم التشغيل بدون شاشة
**المشكلة:** `cv2.imshow()` بيفشل على RPi بدون شاشة.
**الحل:** فلاج `--headless` يوقف كل استدعاءات العرض.

---

*IRISGATE — Iris Recognition Access Control System*
*Built with PyTorch, OpenCV, MediaPipe, and ❤️*
