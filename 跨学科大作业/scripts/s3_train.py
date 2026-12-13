"""S3: ResNet18 迁移学习 - 疟疾细胞图像二分类 (Parasitized / Uninfected)
产出: 训练曲线, 混淆矩阵, 指标表, 错分清单(含置信度), checkpoint
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # OpenMP 双库冲突兜底

import numpy as np                      # 必须最先 import numpy
import random
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- 固定随机种子(可复现) ----------
SEED = 42
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

ENGINEERING_DIR = Path(r"D:\python\深度学习！\跨学科大作业")
OUT_DIR = ENGINEERING_DIR / "outputs" / "s3_baseline"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------- 定位数据集 ----------
def find_cell_images():
    """在 kagglehub 缓存中定位 cell_images 目录.
    Kaggle 包里数据存了两份(外层/内层嵌套), 取最深一层, 其下恰好只有两类子目录"""
    base = ENGINEERING_DIR / "data" / "kagglehub"
    cands = []
    for root, dirs, _ in os.walk(base):
        if "Parasitized" in dirs and "Uninfected" in dirs:
            cands.append(Path(root))
    if not cands:
        raise FileNotFoundError("未找到包含 Parasitized/Uninfected 的数据目录")
    return max(cands, key=lambda p: len(p.parts))

DATA_DIR = find_cell_images()
print(f"数据目录: {DATA_DIR}")

# ---------- 数据划分: 8:1:1 分层 ----------
tf_train = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
tf_eval = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

full_train_ds = datasets.ImageFolder(str(DATA_DIR), transform=tf_train)
full_eval_ds = datasets.ImageFolder(str(DATA_DIR), transform=tf_eval)
CLASSES = full_train_ds.classes
print(f"类别: {CLASSES}, 总数: {len(full_train_ds)}")

# 分层划分: 按类别各自 shuffle 后按比例切
rng = np.random.RandomState(SEED)
targets = np.array(full_train_ds.targets)
idx_train, idx_val, idx_test = [], [], []
for c in range(len(CLASSES)):
    c_idx = np.where(targets == c)[0]
    rng.shuffle(c_idx)
    n = len(c_idx)
    n_tr, n_val = int(n * 0.8), int(n * 0.1)
    idx_train += c_idx[:n_tr].tolist()
    idx_val += c_idx[n_tr:n_tr + n_val].tolist()
    idx_test += c_idx[n_tr + n_val:].tolist()
print(f"划分: train={len(idx_train)}, val={len(idx_val)}, test={len(idx_test)}")

train_ds = Subset(full_train_ds, idx_train)
val_ds = Subset(full_eval_ds, idx_val)
test_ds = Subset(full_eval_ds, idx_test)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH = 64
tl = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0, pin_memory=True)
vl = DataLoader(val_ds, batch_size=BATCH, num_workers=0, pin_memory=True)
tsl = DataLoader(test_ds, batch_size=BATCH, num_workers=0, pin_memory=False)

# ---------- 模型: ImageNet 预训练 ResNet18 ----------
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model = model.to(DEVICE)

EPOCHS = 3
LR = 1e-4
crit = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=LR)

# ---------- 训练 ----------
history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
best_val_acc = 0.0

def evaluate(loader):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad(), torch.amp.autocast("cuda"):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            p = model(x)
            loss_sum += crit(p, y).item() * y.size(0)
            correct += (p.argmax(1) == y).sum().item()
            total += y.size(0)
    return loss_sum / total, correct / total

for ep in range(EPOCHS):
    model.train()
    t0 = time.time()
    loss_sum, correct, total = 0.0, 0, 0
    for x, y in tl:
        x, y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()
        with torch.amp.autocast("cuda"):
            p = model(x)
            loss = crit(p, y)
        loss.backward()
        opt.step()
        loss_sum += loss.item() * y.size(0)
        correct += (p.argmax(1) == y).sum().item()
        total += y.size(0)
    tr_loss, tr_acc = loss_sum / total, correct / total
    va_loss, va_acc = evaluate(vl)
    history["train_loss"].append(tr_loss); history["train_acc"].append(tr_acc)
    history["val_loss"].append(va_loss); history["val_acc"].append(va_acc)
    ck = {"epoch": ep, "model": model.state_dict(), "val_acc": va_acc}
    torch.save(ck, OUT_DIR / "checkpoint_last.pth")
    if va_acc > best_val_acc:
        best_val_acc = va_acc
        torch.save(ck, OUT_DIR / "checkpoint_best.pth")
    print(f"epoch {ep+1}/{EPOCHS} | train_loss {tr_loss:.4f} acc {tr_acc:.4f} "
          f"| val_loss {va_loss:.4f} acc {va_acc:.4f} | {time.time()-t0:.0f}s", flush=True)

# ---------- 测试集评估 ----------
model.load_state_dict(torch.load(OUT_DIR / "checkpoint_best.pth", weights_only=True)["model"])
model.eval()
cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)   # [true, pred]
records = []   # (path, true, pred, conf)
with torch.no_grad(), torch.amp.autocast("cuda"):
    for i, (x, y) in enumerate(tsl):
        p = model(x.to(DEVICE))
        prob, pred = torch.softmax(p.float(), 1).max(1)
        for j in range(y.size(0)):
            t_idx = i * BATCH + j
            true_c, pred_c = y[j].item(), pred[j].item()
            cm[true_c, pred_c] += 1
            if true_c != pred_c:
                fname = full_eval_ds.samples[idx_test[t_idx]][0]
                records.append((fname, CLASSES[true_c], CLASSES[pred_c], float(prob[j].item())))

acc = np.trace(cm) / cm.sum()
prec = np.diag(cm) / np.maximum(cm.sum(0), 1)
rec = np.diag(cm) / np.maximum(cm.sum(1), 1)
f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)

metrics = {
    "seed": SEED, "epochs": EPOCHS, "batch": BATCH, "lr": LR,
    "classes": CLASSES,
    "split": {"train": len(idx_train), "val": len(idx_val), "test": len(idx_test)},
    "test_accuracy": round(float(acc), 4),
    "per_class": {c: {"precision": round(float(prec[i]), 4),
                      "recall": round(float(rec[i]), 4),
                      "f1": round(float(f1[i]), 4)}
                  for i, c in enumerate(CLASSES)},
    "confusion_matrix": cm.tolist(),
}
with open(OUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)

# 错分清单 CSV
import csv
with open(OUT_DIR / "misclassified.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["filepath", "true_label", "pred_label", "confidence"])
    w.writerows(records)

# ---------- 图表 ----------
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(range(1, EPOCHS+1), history["train_loss"], "o-", label="train")
ax[0].plot(range(1, EPOCHS+1), history["val_loss"], "s-", label="val")
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend(); ax[0].set_title("Loss")
ax[1].plot(range(1, EPOCHS+1), history["train_acc"], "o-", label="train")
ax[1].plot(range(1, EPOCHS+1), history["val_acc"], "s-", label="val")
ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy"); ax[1].legend(); ax[1].set_title("Accuracy")
fig.tight_layout(); fig.savefig(OUT_DIR / "training_curve.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(CLASSES))); ax.set_xticklabels(CLASSES, rotation=20)
ax.set_yticks(range(len(CLASSES))); ax.set_yticklabels(CLASSES)
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        ax.text(j, i, str(cm[i, j]), ha="center",
                color="white" if cm[i, j] > cm.max()/2 else "black")
ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Confusion Matrix (acc={acc:.4f})")
fig.colorbar(im); fig.tight_layout()
fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=150); plt.close(fig)

print(f"\n测试集准确率: {acc:.4f} | 错分样本: {len(records)} 张")
print(f"产出目录: {OUT_DIR}")
print("S3_TRAIN_DONE")
