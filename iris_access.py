"""iris_access.py – IRISGATE core: IrisNet model, training, evaluation,
secure storage, and access control.

====  KEY CHANGES vs ORIGINAL  ====

1. DATA-LEAKAGE FIX
   - `train_main()` now reads from pre-split `folders/train`, `folders/val`,
     `folders/test` directories (or the numpy arrays).
   - `--val_ratio` removed; val/test sets come from the prepared split.
   - Dedicated `--evaluate` and `--test` CLI sub-commands.

2. UNIFIED PREPROCESSING
   - `segment_iris()` outputs 224×224 grayscale (uint8) with CLAHE.
   - `gray_to_tensor()` stacks to 3-ch → /255 → ImageNet mean/std.
   - Same pipeline used by IrisSegment.process() in the CV modules.

3. COMPREHENSIVE EVALUATION
   - `eval_main()` computes Accuracy, Precision, Recall, F1, FAR, FRR,
     EER, Confusion Matrix, and per-image latency (ms).

4. EXPORT
   - `export_main()` saves to TorchScript (.pt) and optionally ONNX (.onnx)
     with latency benchmarks.

5. HARDWARE / DOOR
   - `open_door_serial()` sends command over pyserial; falls back to print.
   - `IrisAccessSystem.door_callback` accepts any callable(info).

6. CLI
   - `python iris_access.py train  --data prepared_iris_data/folders ...`
   - `python iris_access.py eval   --data prepared_iris_data/folders/test ...`
   - `python iris_access.py export --model iris_model.pt ...`
   - `python iris_access.py run    [--headless] [--serial COM3] ...`
"""

import argparse
import getpass
import hmac
import json
import logging
import os
import random
import sqlite3
import sys
import time
from collections import deque

import cv2
import numpy as np

try:
    from iris_decision import Policy, decide, frame_score_matrix
except ImportError as _e:  # iris_decision.py must sit next to this file
    raise ImportError(
        "iris_decision.py is missing. Copy it into the same folder as "
        "iris_access.py - it holds the accept/reject policy."
    ) from _e
import torch
import torch.nn as nn
import torch.nn.functional as F
from cryptography.fernet import Fernet
from torch.utils.data import Dataset, DataLoader
from torchvision.models import (
    mobilenet_v3_small, MobileNet_V3_Small_Weights,
    mobilenet_v3_large, MobileNet_V3_Large_Weights,
    resnet18, ResNet18_Weights,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("iris")

# ---------------------------------------------------------------------------
# Constants (shared with iris_segment.py)
# ---------------------------------------------------------------------------
EMB_DIM = 128
IMG_SIZE = 224
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

# ---------------------------------------------------------------------------
# Iris segmentation (image → 224×224 grayscale uint8)
# ---------------------------------------------------------------------------

def segment_iris(img, fallback=False):
    """Detect and crop the iris region from an eye image.

    Returns a 224×224 uint8 grayscale image, or None.
    """
    if img is None or img.size == 0:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    m = min(h, w)
    circles = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT, dp=1.5, minDist=m,
        param1=100, param2=30,
        minRadius=int(m * 0.08), maxRadius=int(m * 0.48),
    )
    if circles is not None:
        x, y, r = circles[0][0]
        r = int(r * 1.05)
    elif fallback:
        x, y, r = w / 2, h / 2, m // 2
    else:
        return None
    x, y = int(x), int(y)
    x0, x1 = max(x - r, 0), min(x + r, w)
    y0, y1 = max(y - r, 0), min(y + r, h)
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0 or min(crop.shape) < 20:
        return None
    crop = cv2.resize(crop, (IMG_SIZE, IMG_SIZE))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(crop)


def gray_to_tensor(gray):
    """Convert 224×224 uint8 grayscale to a normalised 3-ch float tensor."""
    arr = np.stack([gray] * 3, 0).astype(np.float32) / 255.0
    arr = (arr - _MEAN) / _STD
    return torch.from_numpy(arr)

# ---------------------------------------------------------------------------
# IrisNet (configurable backbone → 128-d L2-normalised embedding)
# ---------------------------------------------------------------------------

_BACKBONES = {
    "mobilenet_v3_small": (mobilenet_v3_small, MobileNet_V3_Small_Weights.DEFAULT, 576, "features"),
    "mobilenet_v3_large": (mobilenet_v3_large, MobileNet_V3_Large_Weights.DEFAULT, 960, "features"),
    "resnet18":           (resnet18, ResNet18_Weights.DEFAULT, 512, "resnet"),
}


class IrisNet(nn.Module):
    """Feature extractor + 128-d L2-normalised embedding head."""

    def __init__(self, pretrained=True, backbone="mobilenet_v3_small"):
        super().__init__()
        if backbone not in _BACKBONES:
            raise ValueError(f"Unsupported backbone '{backbone}'. Choose from {list(_BACKBONES)}")
        self.backbone_name = backbone
        builder, weights, feat_dim, kind = _BACKBONES[backbone]
        net = builder(weights=weights if pretrained else None)
        if kind == "features":
            self.features = net.features
        else:
            # ResNet-style: keep everything up to layer4 (exclude avgpool & fc)
            self.features = nn.Sequential(
                net.conv1, net.bn1, net.relu, net.maxpool,
                net.layer1, net.layer2, net.layer3, net.layer4,
            )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.2),
            nn.Linear(feat_dim, EMB_DIM), nn.BatchNorm1d(EMB_DIM),
        )

    def forward(self, x):
        return F.normalize(self.head(self.pool(self.features(x))), dim=1)

# ---------------------------------------------------------------------------
# Dataset discovery & loading  (respects pre-split folders)
# ---------------------------------------------------------------------------
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def discover(root):
    """Walk *root* and return {class_name: [image_paths]} for dirs with ≥1 image."""
    classes = {}
    for dp, _, files in os.walk(root):
        imgs = sorted(os.path.join(dp, f) for f in files if os.path.splitext(f)[1].lower() in EXTS)
        if imgs:
            classes[os.path.relpath(dp, root)] = imgs
    return classes


def load_cache(class_dict, names):
    """Read images listed in *class_dict* for the given *names* (class keys).

    Returns (imgs: list[uint8 224×224], labels: list[int], n_fallback: int).
    """
    imgs, labels, fb = [], [], 0
    for lbl, name in enumerate(names):
        for p in class_dict[name]:
            raw = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if raw is None:
                continue
            g = segment_iris(raw, fallback=False)
            if g is None:
                g = segment_iris(raw, fallback=True)
                fb += 1
            if g is not None:
                imgs.append(g)
                labels.append(lbl)
    log.info("  Images: %d | Fallback crops: %d", len(imgs), fb)
    return imgs, labels


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

def augment(g):
    """Apply geometric, photometric, and light occlusion augmentations."""
    h, w = g.shape
    ang = random.uniform(-10, 10)
    scale = random.uniform(0.95, 1.05)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, scale)
    M[0, 2] += random.uniform(-0.04 * w, 0.04 * w)
    M[1, 2] += random.uniform(-0.04 * h, 0.04 * h)
    g = cv2.warpAffine(g, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    # Brightness, contrast, and mild gamma jitter
    arr = g.astype(np.float32) * random.uniform(0.75, 1.25) + random.uniform(-20, 20)
    arr = np.clip(arr, 0, 255)
    if random.random() < 0.5:
        gamma = random.uniform(0.8, 1.25)
        arr = ((arr / 255.0) ** gamma) * 255.0
    g = np.clip(arr, 0, 255).astype(np.uint8)

    if random.random() < 0.25:
        g = cv2.GaussianBlur(g, (3, 3), random.uniform(0.4, 1.2))

    # Light cutout to simulate eyelashes / specular reflections
    if random.random() < 0.35:
        eh = random.randint(int(h * 0.08), int(h * 0.18))
        ew = random.randint(int(w * 0.08), int(w * 0.22))
        ey = random.randint(0, h - eh)
        ex = random.randint(0, w - ew)
        g[ey:ey + eh, ex:ex + ew] = int(np.mean(g))
    return g


class IrisDS(Dataset):
    def __init__(self, imgs, labels, train=False):
        self.imgs, self.labels, self.train = imgs, labels, train

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        g = augment(self.imgs[i]) if self.train else self.imgs[i]
        return gray_to_tensor(g), self.labels[i]


# ---------------------------------------------------------------------------
# ArcFace loss
# ---------------------------------------------------------------------------

class ArcFace(nn.Module):
    def __init__(self, n_cls, s=32.0, m=0.40):
        super().__init__()
        self.W = nn.Parameter(torch.empty(n_cls, EMB_DIM))
        nn.init.xavier_uniform_(self.W)
        self.s, self.m = s, m

    def forward(self, emb, labels):
        cos = F.linear(emb, F.normalize(self.W)).clamp(-1 + 1e-7, 1 - 1e-7)
        target = torch.cos(torch.acos(cos) + self.m)
        onehot = F.one_hot(labels, cos.size(1)).bool()
        return F.cross_entropy(torch.where(onehot, target, cos) * self.s, labels)


# ---------------------------------------------------------------------------
# Embedding extraction & pair-wise evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def embed_all(model, imgs, dev, bs=128):
    model.eval()
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.stack([gray_to_tensor(g) for g in imgs[i:i + bs]]).to(dev)
        out.append(model(x).cpu())
    return torch.cat(out).numpy()


def evaluate_pairwise(emb, labels, target_far=1e-3):
    """Pairwise evaluation: EER, threshold, FAR, FRR."""
    labels = np.array(labels)
    sim = emb @ emb.T
    iu = np.triu_indices(len(labels), k=1)
    s, same = sim[iu], (labels[:, None] == labels[None, :])[iu]
    gen, imp = s[same], s[~same]
    if len(gen) == 0 or len(imp) == 0:
        return None
    ts = np.linspace(-1, 1, 2001)
    far = np.array([(imp >= t).mean() for t in ts])
    frr = np.array([(gen < t).mean() for t in ts])
    k = int(np.argmin(np.abs(far - frr)))
    idx = np.where(far <= target_far)[0]
    kt = int(idx[0]) if len(idx) else len(ts) - 1
    return dict(eer=float((far[k] + frr[k]) / 2), eer_thr=float(ts[k]),
                thr=float(ts[kt]), far=float(far[kt]), frr=float(frr[kt]),
                n_gen=len(gen), n_imp=len(imp))


# ---------------------------------------------------------------------------
# TRAIN (reads pre-split data)
# ---------------------------------------------------------------------------

def train_main():
    ap = argparse.ArgumentParser(description="Train IrisNet on pre-split data")
    ap.add_argument("--data", required=True,
                    help="Root of prepared data, e.g. prepared_iris_data/folders")
    ap.add_argument("--backbone", default="mobilenet_v3_small",
                    choices=list(_BACKBONES.keys()),
                    help="CNN backbone architecture")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--margin", type=float, default=0.40, help="ArcFace angular margin")
    ap.add_argument("--scale", type=float, default=32.0, help="ArcFace feature scale")
    ap.add_argument("--target_far", type=float, default=1e-3)
    ap.add_argument("--resume", default=None, help="Optional checkpoint to fine-tune from")
    ap.add_argument("--out", default="iris_model.pt")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- Load pre-split folders ----
    train_dir = os.path.join(a.data, "train")
    val_dir   = os.path.join(a.data, "val")

    if not os.path.isdir(train_dir) or not os.path.isdir(val_dir):
        sys.exit(f"ERROR: Expected {train_dir} and {val_dir} to exist.\n"
                 f"Pass --data pointing to the 'folders' directory containing train/val/test.")

    train_cls = discover(train_dir)
    val_cls   = discover(val_dir)

    # Build a unified label mapping (consistent across train/val/test)
    all_names = sorted(set(train_cls.keys()) | set(val_cls.keys()))
    name2lbl = {n: i for i, n in enumerate(all_names)}
    n_classes = len(all_names)
    log.info("Identities: %d (train dirs: %d, val dirs: %d)",
             n_classes, len(train_cls), len(val_cls))

    log.info("Loading training images...")
    tr_imgs, tr_labels = [], []
    for name, paths in train_cls.items():
        for p in paths:
            raw = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if raw is None:
                continue
            g = segment_iris(raw, fallback=False)
            if g is None:
                g = segment_iris(raw, fallback=True)
            if g is not None:
                tr_imgs.append(g)
                tr_labels.append(name2lbl[name])
    log.info("  Train: %d images", len(tr_imgs))

    log.info("Loading validation images...")
    va_imgs, va_labels = [], []
    for name, paths in val_cls.items():
        for p in paths:
            raw = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if raw is None:
                continue
            g = segment_iris(raw, fallback=False)
            if g is None:
                g = segment_iris(raw, fallback=True)
            if g is not None:
                va_imgs.append(g)
                va_labels.append(name2lbl[name])
    log.info("  Val: %d images", len(va_imgs))

    # ---- Dataloaders ----
    dl = DataLoader(IrisDS(tr_imgs, tr_labels, train=True),
                    batch_size=a.batch, shuffle=True, num_workers=0, drop_last=True)

    model = IrisNet(pretrained=not bool(a.resume), backbone=a.backbone).to(dev)
    best = 1.0
    if a.resume:
        ckpt = torch.load(a.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ckpt["model"])
        log.info("Resumed weights from %s (previous EER=%.2f%%)", a.resume, float(ckpt.get("eer", 1.0)) * 100)
    arc = ArcFace(n_classes, s=a.scale, m=a.margin).to(dev)
    opt = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": a.lr * 0.3},
        {"params": list(model.head.parameters()) + list(arc.parameters()), "lr": a.lr},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-5)

    for ep in range(1, a.epochs + 1):
        model.train()
        tot = 0.0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            loss = arc(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        sched.step()

        # ---- Validate ----
        res = evaluate_pairwise(embed_all(model, va_imgs, dev), va_labels, a.target_far)
        msg = f"epoch {ep:02d} | loss {tot / max(len(dl), 1):.3f}"
        if res:
            msg += (f" | EER {res['eer']*100:.2f}%"
                    f" | thr@FAR {res['thr']:.3f}"
                    f" (FAR {res['far']*100:.3f}%, FRR {res['frr']*100:.2f}%)")
            if res["eer"] < best:
                best = res["eer"]
                torch.save({
                    "model": model.state_dict(),
                    "backbone": a.backbone,
                    "threshold": res["thr"],
                    "eer": res["eer"],
                    "far": res["far"],
                    "frr": res["frr"],
                    "n_classes": n_classes,
                    "label_map": name2lbl,
                }, a.out)
                msg += "  <- saved"
        print(msg)

    print(f"\nBest validation EER: {best*100:.2f}% | Model saved: {a.out}")


# ---------------------------------------------------------------------------
# EVALUATE on test set (comprehensive metrics)
# ---------------------------------------------------------------------------

def eval_main():
    ap = argparse.ArgumentParser(description="Evaluate IrisNet on the test split")
    ap.add_argument("--data", required=True,
                    help="Test folder, e.g. prepared_iris_data/folders/test")
    ap.add_argument("--model", default="iris_model.pt")
    ap.add_argument("--target_far", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(a.model, map_location=dev, weights_only=False)
    backbone = ckpt.get("backbone", "mobilenet_v3_small")
    model = IrisNet(pretrained=False, backbone=backbone)
    model.load_state_dict(ckpt["model"])
    model.to(dev).eval()
    thr = float(ckpt["threshold"])
    label_map = ckpt.get("label_map", {})

    # ---- Load test images ----
    test_cls = discover(a.data)
    if not test_cls:
        sys.exit(f"No images found in {a.data}")
    test_names = sorted(test_cls.keys())
    name2lbl = {n: label_map.get(n, i) for i, n in enumerate(test_names)}

    imgs, labels = [], []
    for name in test_names:
        for p in test_cls[name]:
            raw = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if raw is None:
                continue
            g = segment_iris(raw, fallback=False)
            if g is None:
                g = segment_iris(raw, fallback=True)
            if g is not None:
                imgs.append(g)
                labels.append(name2lbl[name])
    log.info("Test images loaded: %d across %d identities", len(imgs), len(test_names))

    # ---- Embeddings + latency ----
    latencies = []
    all_embs = []
    model.eval()
    with torch.no_grad():
        for g in imgs:
            x = gray_to_tensor(g).unsqueeze(0).to(dev)
            t0 = time.perf_counter()
            emb = model(x)
            if dev == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000)
            all_embs.append(emb.squeeze(0).cpu().numpy())
    emb_matrix = np.stack(all_embs)
    labels_arr = np.array(labels)

    # ---- Pairwise metrics ----
    pair_res = evaluate_pairwise(emb_matrix, labels, a.target_far)

    # ---- Classification metrics (1-NN using threshold) ----
    sim = emb_matrix @ emb_matrix.T
    n = len(labels_arr)
    unique_labels = sorted(set(labels))
    n_cls = len(unique_labels)

    # For each sample, find the nearest neighbor (excluding self)
    np.fill_diagonal(sim, -2)
    nn_idx = sim.argmax(axis=1)
    nn_scores = sim[np.arange(n), nn_idx]
    nn_labels = labels_arr[nn_idx]

    # Predicted: if score >= threshold → neighbor's label, else → -1 (reject)
    pred = np.where(nn_scores >= thr, nn_labels, -1)

    # Accuracy (considering rejects as wrong)
    correct = (pred == labels_arr).sum()
    accuracy = correct / n

    # Per-class precision, recall, F1
    from collections import Counter
    tp_total, fp_total, fn_total = 0, 0, 0
    per_class = {}
    for c in unique_labels:
        tp = int(((pred == c) & (labels_arr == c)).sum())
        fp = int(((pred == c) & (labels_arr != c)).sum())
        fn = int(((pred != c) & (labels_arr == c)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        per_class[c] = {"precision": prec, "recall": rec, "f1": f1}
        tp_total += tp; fp_total += fp; fn_total += fn

    macro_prec = np.mean([v["precision"] for v in per_class.values()])
    macro_rec  = np.mean([v["recall"]    for v in per_class.values()])
    macro_f1   = np.mean([v["f1"]        for v in per_class.values()])
    micro_prec = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0
    micro_rec  = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0

    # Confusion matrix
    cm = np.zeros((n_cls, n_cls), dtype=int)
    lbl2idx = {l: i for i, l in enumerate(unique_labels)}
    for true, p in zip(labels_arr, pred):
        if p in lbl2idx:
            cm[lbl2idx[true], lbl2idx[p]] += 1

    # ---- Print results ----
    print("\n" + "=" * 60)
    print("          IRISGATE – Test Set Evaluation Report")
    print("=" * 60)
    print(f"  Test images        : {n}")
    print(f"  Identities         : {n_cls}")
    print(f"  Threshold          : {thr:.4f}")
    print(f"  Accuracy (1-NN)    : {accuracy*100:.2f}%")
    print(f"  Macro Precision    : {macro_prec*100:.2f}%")
    print(f"  Macro Recall       : {macro_rec*100:.2f}%")
    print(f"  Macro F1-Score     : {macro_f1*100:.2f}%")
    if pair_res:
        print(f"  EER                : {pair_res['eer']*100:.4f}%")
        print(f"  EER Threshold      : {pair_res['eer_thr']:.4f}")
        print(f"  FAR@{a.target_far}      : {pair_res['far']*100:.4f}%")
        print(f"  FRR@{a.target_far}      : {pair_res['frr']*100:.2f}%")
        print(f"  Genuine pairs      : {pair_res['n_gen']}")
        print(f"  Impostor pairs     : {pair_res['n_imp']}")
    print(f"  Latency mean       : {np.mean(latencies):.2f} ms")
    print(f"  Latency p50        : {np.median(latencies):.2f} ms")
    print(f"  Latency p95        : {np.percentile(latencies, 95):.2f} ms")
    print(f"  Latency p99        : {np.percentile(latencies, 99):.2f} ms")
    print("=" * 60)

    # Save confusion matrix
    cm_path = os.path.splitext(a.model)[0] + "_confusion_matrix.npy"
    np.save(cm_path, cm)
    print(f"Confusion matrix ({n_cls}×{n_cls}) saved to {cm_path}")

    # Save full report
    report = {
        "n_images": n, "n_classes": n_cls, "threshold": thr,
        "accuracy": accuracy, "macro_precision": macro_prec,
        "macro_recall": macro_rec, "macro_f1": macro_f1,
        "latency_mean_ms": float(np.mean(latencies)),
        "latency_p50_ms": float(np.median(latencies)),
        "latency_p95_ms": float(np.percentile(latencies, 95)),
    }
    if pair_res:
        report.update(pair_res)
    report_path = os.path.splitext(a.model)[0] + "_eval_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Full report saved to {report_path}")


# ---------------------------------------------------------------------------
# EXPORT (TorchScript + optional ONNX)
# ---------------------------------------------------------------------------

def export_main():
    ap = argparse.ArgumentParser(description="Export IrisNet for deployment")
    ap.add_argument("--model", default="iris_model.pt")
    ap.add_argument("--onnx", action="store_true", help="Also export ONNX")
    ap.add_argument("--bench_iters", type=int, default=100,
                    help="Number of iterations for latency benchmark")
    a = ap.parse_args()

    dev = "cpu"  # deployment target is RPi
    ckpt = torch.load(a.model, map_location=dev, weights_only=False)
    backbone = ckpt.get("backbone", "mobilenet_v3_small")
    model = IrisNet(pretrained=False, backbone=backbone)
    model.load_state_dict(ckpt["model"])
    model.eval()

    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)

    # TorchScript
    ts_path = os.path.splitext(a.model)[0] + "_scripted.pt"
    scripted = torch.jit.trace(model, dummy)
    scripted.save(ts_path)
    print(f"TorchScript saved: {ts_path} ({os.path.getsize(ts_path)/1024/1024:.1f} MB)")

    # ONNX
    if a.onnx:
        onnx_path = os.path.splitext(a.model)[0] + ".onnx"
        torch.onnx.export(model, dummy, onnx_path,
                          input_names=["input"], output_names=["embedding"],
                          dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
                          opset_version=13)
        print(f"ONNX saved: {onnx_path} ({os.path.getsize(onnx_path)/1024/1024:.1f} MB)")

    # Latency benchmark
    with torch.no_grad():
        # Warm up
        for _ in range(10):
            model(dummy)
        times = []
        for _ in range(a.bench_iters):
            t0 = time.perf_counter()
            model(dummy)
            times.append((time.perf_counter() - t0) * 1000)

    print(f"\nLatency benchmark ({a.bench_iters} iters on {dev}):")
    print(f"  Mean : {np.mean(times):.2f} ms")
    print(f"  P50  : {np.median(times):.2f} ms")
    print(f"  P95  : {np.percentile(times, 95):.2f} ms")
    print(f"  P99  : {np.percentile(times, 99):.2f} ms")
    target = 1500  # ms budget for full pipeline
    model_pct = np.mean(times) / target * 100
    print(f"  Model uses {model_pct:.1f}% of the {target}ms latency budget")


# ---------------------------------------------------------------------------
# Encryption / SecureStore (unchanged logic, cleaner formatting)
# ---------------------------------------------------------------------------

def load_key(path="secret.key"):
    env = os.environ.get("IRIS_KEY")
    if env:
        return env.encode()
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    key = Fernet.generate_key()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(key)
    log.warning("New encryption key generated at %s — back it up!", path)
    return key


class SecureStore:
    def __init__(self, db_path, key):
        self.f = Fernet(key)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS employees "
            "(emp_id TEXT PRIMARY KEY, blob BLOB NOT NULL)")
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS access_log ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, emp_id TEXT,"
            "score REAL, granted INTEGER, reason TEXT)")
        self.conn.commit()

    def exists(self, emp_id):
        return self.conn.execute(
            "SELECT 1 FROM employees WHERE emp_id=?", (emp_id,)
        ).fetchone() is not None

    def put(self, emp_id, record):
        blob = self.f.encrypt(json.dumps(record).encode())
        self.conn.execute("INSERT OR REPLACE INTO employees VALUES (?,?)", (emp_id, blob))
        self.conn.commit()

    def all(self):
        out = {}
        for emp_id, blob in self.conn.execute("SELECT emp_id, blob FROM employees"):
            out[emp_id] = json.loads(self.f.decrypt(blob))
        return out

    def delete(self, emp_id):
        self.conn.execute("DELETE FROM employees WHERE emp_id=?", (emp_id,))
        self.conn.commit()

    def log_access(self, emp_id, score, granted, reason):
        self.conn.execute(
            "INSERT INTO access_log (ts, emp_id, score, granted, reason) VALUES (?,?,?,?,?)",
            (time.time(), emp_id, float(score), int(granted), reason))
        self.conn.commit()

    def close(self):
        self.conn.close()


# ---------------------------------------------------------------------------
# Door callback (pyserial with fallback)
# ---------------------------------------------------------------------------

def make_door_callback(serial_port=None, baud=9600, open_cmd=b"OPEN\n"):
    """Return a door-opening callable.

    If *serial_port* is given (e.g. 'COM3' or '/dev/ttyUSB0'), sends *open_cmd*
    over pyserial.  Otherwise prints to the terminal.
    """
    ser = None
    if serial_port:
        try:
            import serial
            ser = serial.Serial(serial_port, baud, timeout=1)
            log.info("Serial door control on %s @ %d baud", serial_port, baud)
        except Exception as e:
            log.warning("Cannot open serial %s: %s — falling back to print", serial_port, e)
            ser = None

    def callback(info):
        msg = (f">>> DOOR OPEN | {info['name']} | {info['job']} "
               f"| {info['department']} | age {info['age']}")
        print(msg)
        if ser is not None:
            try:
                ser.write(open_cmd)
                ser.flush()
            except Exception as e:
                log.error("Serial write failed: %s", e)

    return callback


# ---------------------------------------------------------------------------
# IrisAccessSystem (runtime access control)
# ---------------------------------------------------------------------------

class IrisAccessSystem:
    def __init__(self, model_path="iris_model.pt", db_path="company.db",
                 key_path="secret.key", door_callback=None, liveness_fn=None,
                 max_fails=5, window_s=60, lock_s=120,
                 min_enroll_images=4, device="cpu",
                 margin=0.08, enroll_thr=0.35,
                 min_valid_frames=3, min_frame_hits=2):
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        backbone = ckpt.get("backbone", "mobilenet_v3_small")
        self.model = IrisNet(pretrained=False, backbone=backbone)
        self.model.load_state_dict(ckpt["model"])
        self.model.to(device).eval()
        self.device = device
        self.threshold = float(ckpt["threshold"])
        # Where the numbers came from. Overwritten by set_policy()
        # once calibrate.py has measured them on the real camera.
        self._threshold_source = "checkpoint (Kaggle test set)"
        self._margin_source = "default, not measured"
        log.info("Threshold=%.3f | Training EER=%.2f%%",
                 self.threshold, ckpt.get("eer", 0) * 100)

        self.store = SecureStore(db_path, load_key(key_path))
        self.door_callback = door_callback
        self.liveness_fn = liveness_fn
        self.max_fails, self.window_s, self.lock_s = max_fails, window_s, lock_s
        self.min_enroll_images = min_enroll_images
        # Margin between the best and second-best identity. A small margin means
        # the top match is not trustworthy, even if it clears the threshold.
        self.margin = margin
        # Looser threshold used only while enrolling (consistency of the captures
        # with their own centroid). Verification keeps self.threshold.
        self.enroll_thr = enroll_thr
        self.min_valid_frames = min_valid_frames
        self.min_frame_hits = min_frame_hits
        self._fails = deque()
        self._locked_until = 0.0
        self._load_cache()
        self._build_policy()

    def _build_policy(self):
        """One place that says how a decision is made.

        threshold/margin are NOT measured numbers until calibrate.py has been
        run on this camera. threshold_source/margin_source say where they came
        from so a log line never implies more certainty than we have.
        """
        self.policy = Policy(
            threshold=float(self.threshold),
            margin=float(self.margin),
            min_valid_frames=int(self.min_valid_frames),
            min_frame_hits=int(self.min_frame_hits),
            threshold_source=self._threshold_source,
            margin_source=self._margin_source,
        )
        log.info("Decision policy: %s", self.policy.describe())

    def set_policy(self, threshold=None, margin=None,
                   threshold_source="calibrated on camera",
                   margin_source="calibrated on camera"):
        """Called by calibrate.py once the real numbers are measured."""
        if threshold is not None:
            self.threshold = float(threshold)
        if margin is not None:
            self.margin = float(margin)
        self._threshold_source = threshold_source
        self._margin_source = margin_source
        self._build_policy()

    def _load_cache(self):
        self.cache = {}
        for emp_id, rec in self.store.all().items():
            self.cache[emp_id] = (rec["info"],
                                  np.array(rec["embeddings"], dtype=np.float32))
        log.info("Loaded %d employees", len(self.cache))

    def close(self):
        self.store.close()

    @torch.no_grad()
    def embed(self, img):
        """Compute 128-d embedding from a BGR or grayscale image (eye crop or full)."""
        is_crop = img is not None and img.size > 0 and max(img.shape[:2]) <= 260
        g = segment_iris(img, fallback=is_crop)
        if g is None:
            return None
        x = gray_to_tensor(g).unsqueeze(0).to(self.device)
        v = self.model(x).squeeze(0).cpu().numpy()
        n = np.linalg.norm(v)
        return None if n == 0 else (v / n).astype(np.float32)

    def _score(self, embs):
        # Max cosine similarity, averaged over the captured frames. This is the
        # same quantity the checkpoint threshold was calibrated on (1-NN cosine),
        # so the stored threshold is meaningful again.
        scores = {}
        E = np.stack(embs)
        for emp_id, (_, stored) in self.cache.items():
            sim = E @ stored.T
            scores[emp_id] = float(sim.max(axis=1).mean())
        return scores

    @staticmethod
    def _check_admin(pin):
        expected = os.environ.get("IRIS_ADMIN_PIN") or "12345"
        return hmac.compare_digest(str(pin), expected)

    def unlock(self, admin_pin):
        """Clear temporary lockout if admin PIN is valid."""
        if not self._check_admin(admin_pin):
            return False, "Wrong Admin PIN"
        self._locked_until = 0.0
        self._fails.clear()
        log.info("System unlocked by admin")
        return True, "System unlocked"

    def clear_employees(self, admin_pin):
        """Delete all enrolled employees (requires Admin PIN)."""
        if not self._check_admin(admin_pin):
            return False, "Wrong Admin PIN"
        self.store.conn.execute("DELETE FROM employees")
        self.store.conn.commit()
        self._load_cache()
        log.warning("All employees cleared from database by admin")
        return True, "All employees cleared. Please re-register."

    def register(self, admin_pin, emp_id, name, age, job, dept,
                 eye_images, overwrite=False):
        if not self._check_admin(admin_pin):
            log.warning("Unauthorized registration attempt")
            return False, "Unauthorized: set IRIS_ADMIN_PIN env variable"
        if self.store.exists(emp_id) and not overwrite:
            return False, "Employee already registered (use overwrite=True)"
        if len(eye_images) < self.min_enroll_images:
            return False, f"Need at least {self.min_enroll_images} images"
        embs = [e for e in (self.embed(i) for i in eye_images) if e is not None]
        if len(embs) < self.min_enroll_images:
            return False, "Too many images failed iris detection"
        E = np.stack(embs)
        centroid = E.mean(axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-12)
        to_centroid = E @ centroid
        if float(to_centroid.min()) < self.enroll_thr:
            return False, ("Captures are inconsistent (different eyes or bad quality). "
                           "Look straight at the camera and keep the eye still.")
        consistency_pct = int(round(float(to_centroid.mean()) * 100))
        for other_id, (_, stored) in self.cache.items():
            if other_id == emp_id:
                continue
            other_centroid = stored.mean(axis=0)
            other_centroid = other_centroid / (np.linalg.norm(other_centroid) + 1e-12)
            if float(centroid @ other_centroid) >= self.threshold + 0.05:
                return False, f"Iris already registered for employee {other_id}"
        self.store.put(emp_id, {
            "info": {"id": emp_id, "name": name, "age": age,
                     "job": job, "department": dept},
            "embeddings": E.tolist()})
        self._load_cache()
        log.info("Registered employee %s (consistency=%d%%)", emp_id, consistency_pct)
        return True, f"Registration successful (Iris recognition readiness: {consistency_pct}%)"

    def verify(self, frames):
        now = time.time()
        if now < self._locked_until:
            return (False, None, 0.0,
                    f"System locked ({int(self._locked_until - now)}s remaining)")
        if not self.cache:
            return False, None, 0.0, "No employees registered"

        if isinstance(frames, np.ndarray):
            frames = [frames]
        n_attempt = len(frames)
        embs = [e for e in (self.embed(f) for f in frames) if e is not None]
        if not embs:
            return self._deny(0.0, "No iris detected")
        if self.liveness_fn is not None and not self.liveness_fn(frames):
            return self._deny(0.0, "Liveness check failed")

        # Per-frame scores, so the policy can demand frame-level evidence
        # instead of trusting an average that one lucky frame can lift.
        ids = list(self.cache)
        templates = [self.cache[i][1] for i in ids]
        F = frame_score_matrix(embs, templates)
        d = decide(F, ids, self.policy, n_attempt_frames=n_attempt)

        second = d.second_id if d.second_id is not None else "-"
        second_s = -1.0 if (d.second_score is None or np.isnan(d.second_score)) else d.second_score
        marg = -1.0 if not np.isfinite(d.margin) else d.margin
        log.info("Scores: best=%s %.3f | second=%s %.3f | margin=%.3f | "
                 "hits=%d/%d frames=%d/%d",
                 d.best_id, d.best_score, second, second_s, marg,
                 d.hits, d.n_valid, d.n_valid, n_attempt)

        if not d.granted:
            return self._deny(d.best_score, d.reason)

        info = self.cache[d.best_id][0]
        self.store.log_access(d.best_id, d.best_score, True, "granted")
        log.info("GRANTED: %s (%.3f)", d.best_id, d.best_score)
        if self.door_callback:
            self.door_callback(info)
        return True, info, d.best_score, "Access granted"

    def _deny(self, score, reason):
        now = time.time()
        self._fails.append(now)
        while self._fails and now - self._fails[0] > self.window_s:
            self._fails.popleft()
        if len(self._fails) >= self.max_fails:
            self._locked_until = now + self.lock_s
            self._fails.clear()
            log.warning("Temporary lockout after repeated failures")
        self.store.log_access(None, score, False, reason)
        log.info("DENIED: %s (%.3f)", reason, score)
        return False, None, score, reason


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print("Usage: python iris_access.py {train|eval|export|run} [options]")
        sys.exit(1)

    cmd = sys.argv.pop(1)

    if cmd == "train":
        train_main()
    elif cmd == "eval":
        eval_main()
    elif cmd == "export":
        export_main()
    elif cmd == "run":
        # Defer to main.py's run logic – but also support standalone
        from main import run_main as _run_main
        _run_main()
    else:
        print(f"Unknown command: {cmd}")
        print("Usage: python iris_access.py {train|eval|export|run} [options]")
        sys.exit(1)


if __name__ == "__main__":
    main()
