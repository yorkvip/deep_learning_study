"""S4: 图像预处理对比实验
设计A(消融): S3最佳模型 + 测试集端预处理 -> 准确率变化
设计B(重训): 全数据集预处理后重训(同划分/同超参) -> 准确率变化
质量评价: 手写 SSIM / PSNR, 原图 vs 各预处理
产出: 消融表, 重训表, 质量指标表, 预处理对比图板
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np                      # 最先 import numpy
import random, json, time, csv
from pathlib import Path

import cv2
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, Dataset
from torchvision import datasets, transforms, models
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]   # 中文字体
plt.rcParams["axes.unicode_minus"] = False

SEED = 42
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

ENGINEERING_DIR = Path(r"D:\python\深度学习！\跨学科大作业")
S3_DIR = ENGINEERING_DIR / "outputs" / "s3_baseline"
OUT_DIR = ENGINEERING_DIR / "outputs" / "s4_preprocess"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------- 定位数据集 ----------------
def find_cell_images():
    """Kaggle 包里数据存了两份(外层/内层嵌套), 取最深一层, 其下恰好只有两类子目录"""
    base = ENGINEERING_DIR / "data" / "kagglehub"
    cands = []
    for root, dirs, _ in os.walk(base):
        if "Parasitized" in dirs and "Uninfected" in dirs:
            cands.append(Path(root))
    if not cands:
        raise FileNotFoundError("数据目录未找到")
    return max(cands, key=lambda p: len(p.parts))

DATA_DIR = find_cell_images()

# ---------------- 预处理函数 (PIL -> PIL) ----------------
def _pil_to_cv(img):
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

def _cv_to_pil(img):
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

def apply_clahe(img: Image.Image) -> Image.Image:
    """LAB 空间对亮度通道做 CLAHE, 保持色彩不失真"""
    bgr = _pil_to_cv(img)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return _cv_to_pil(cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR))

def apply_denoise(img: Image.Image) -> Image.Image:
    """快速非局部均值去噪, 保持边缘. 参数: h=5, template=7, search=7
    (search 窗由默认 21 收窄到 7 以控制 CPU 耗时, 全部实验口径统一)"""
    bgr = _pil_to_cv(img)
    return _cv_to_pil(cv2.fastNlMeansDenoisingColored(bgr, None, 5, 5, 7, 7))

def apply_sharpen(img: Image.Image) -> Image.Image:
    """非锐化掩模: 原图 1.5 倍减去高斯模糊 0.5 倍"""
    bgr = _pil_to_cv(img)
    blur = cv2.GaussianBlur(bgr, (0, 0), 2.0)
    return _cv_to_pil(cv2.addWeighted(bgr, 1.5, blur, -0.5, 0))

PRE_OPS = {"clahe": apply_clahe, "denoise": apply_denoise, "sharpen": apply_sharpen}

class PreImageFolder(datasets.ImageFolder):
    """ImageFolder + 每样本实时预处理"""
    def __init__(self, root, transform=None, pre_fn=None):
        super().__init__(root, transform=transform)
        self.pre_fn = pre_fn
    def __getitem__(self, idx):
        path, target = self.samples[idx]
        img = self.loader(path)
        if self.pre_fn is not None:
            img = self.pre_fn(img)
        if self.transform is not None:
            img = self.transform(img)
        return img, target

# ---------------- SSIM / PSNR 手写实现 ----------------
def _gaussian_kernel(k=11, sigma=1.5):
    ax = np.arange(k) - (k - 1) / 2.0
    g = np.exp(-(ax ** 2) / (2 * sigma ** 2))
    kern = np.outer(g, g)
    return kern / kern.sum()

def ssim_gray(img1, img2, k=11, sigma=1.5, L=1.0):
    """Wang et al. 2004 标准实现, 输入 float 图像 [0,1], 返回均值 SSIM"""
    a = img1.astype(np.float64); b = img2.astype(np.float64)
    kern = _gaussian_kernel(k, sigma)
    mu1 = cv2.filter2D(a, -1, kern); mu2 = cv2.filter2D(b, -1, kern)
    s1 = cv2.filter2D(a * a, -1, kern) - mu1 ** 2
    s2 = cv2.filter2D(b * b, -1, kern) - mu2 ** 2
    s12 = cv2.filter2D(a * b, -1, kern) - mu1 * mu2
    C1, C2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    num = (2 * mu1 * mu2 + C1) * (2 * s12 + C2)
    den = (mu1 ** 2 + mu2 ** 2 + C1) * (s1 + s2 + C2)
    return float(np.mean(num / den))

def psnr(img1, img2, L=1.0):
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    return float(10 * np.log10((L ** 2) / max(mse, 1e-12)))

# ---------------- 数据划分 (与 S3 完全一致) ----------------
tf_train = transforms.Compose([
    transforms.Resize((128, 128)), transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
tf_eval = transforms.Compose([
    transforms.Resize((128, 128)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

base_ds = datasets.ImageFolder(str(DATA_DIR))       # 仅用于取 targets/samples
CLASSES = base_ds.classes
targets = np.array(base_ds.targets)
rng = np.random.RandomState(SEED)
idx_train, idx_val, idx_test = [], [], []
for c in range(len(CLASSES)):
    c_idx = np.where(targets == c)[0]
    rng.shuffle(c_idx)
    n = len(c_idx); n_tr, n_val = int(n * 0.8), int(n * 0.1)
    idx_train += c_idx[:n_tr].tolist()
    idx_val += c_idx[n_tr:n_tr + n_val].tolist()
    idx_test += c_idx[n_tr + n_val:].tolist()
print(f"类别 {CLASSES} | train {len(idx_train)} / val {len(idx_val)} / test {len(idx_test)}")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH, EPOCHS, LR = 64, 3, 1e-4

# ---------------- 通用训练/评估函数 (与 S3 同超参) ----------------
def build_model():
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
    return m.to(DEVICE)

def run_train(train_ds, val_ds, tag):
    """训练并返回最佳模型; 用小 epoch 检查点保存到 s4 目录"""
    tl = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0, pin_memory=True)
    vl = DataLoader(val_ds, batch_size=BATCH, num_workers=0, pin_memory=True)
    model = build_model()
    crit = nn.CrossEntropyLoss(); opt = torch.optim.Adam(model.parameters(), lr=LR)
    best = 0.0
    for ep in range(EPOCHS):
        model.train()
        t0 = time.time()
        for x, y in tl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            with torch.amp.autocast("cuda"):
                loss = crit(model(x), y)
            loss.backward(); opt.step()
        # val
        model.eval(); correct = 0; total = 0
        with torch.no_grad(), torch.amp.autocast("cuda"):
            for x, y in vl:
                p = model(x.to(DEVICE))
                correct += (p.argmax(1).cpu() == y).sum().item(); total += y.size(0)
        va = correct / total
        if va > best:
            best = va
            torch.save({"model": model.state_dict(), "val_acc": va}, OUT_DIR / f"best_{tag}.pth")
        print(f"[{tag}] epoch {ep+1}/{EPOCHS} val_acc {va:.4f} ({time.time()-t0:.0f}s)", flush=True)
    model.load_state_dict(torch.load(OUT_DIR / f"best_{tag}.pth", weights_only=True)["model"])
    return model

def test_acc(model, test_ds):
    ts = DataLoader(test_ds, batch_size=BATCH, num_workers=0)
    model.eval(); correct = 0; total = 0
    with torch.no_grad(), torch.amp.autocast("cuda"):
        for x, y in ts:
            p = model(x.to(DEVICE))
            correct += (p.argmax(1).cpu() == y).sum().item(); total += y.size(0)
    return correct / total

results = {"design_A_inference_side": {}, "design_B_retrain": {}}

# ---------------- 设计 A: 推理端消融 (加载 S3 最佳模型) ----------------
print("== 设计 A: 推理端消融 ==", flush=True)
ck = torch.load(S3_DIR / "checkpoint_best.pth", weights_only=True)
modelA = build_model()
modelA.load_state_dict(ck["model"])
eval_ds_plain = datasets.ImageFolder(str(DATA_DIR), transform=tf_eval)
test_plain = Subset(eval_ds_plain, idx_test)
acc_plain = test_acc(modelA, test_plain)
results["design_A_inference_side"]["none"] = round(acc_plain, 4)
print(f"[A] 原图基线 acc {acc_plain:.4f}", flush=True)
for name, fn in PRE_OPS.items():
    ds = PreImageFolder(str(DATA_DIR), transform=tf_eval, pre_fn=fn)
    acc = test_acc(modelA, Subset(ds, idx_test))
    results["design_A_inference_side"][name] = round(acc, 4)
    print(f"[A] 推理端 {name} acc {acc:.4f}", flush=True)

# ---------------- 设计 B: 全数据集预处理重训 ----------------
print("== 设计 B: 全数据集预处理重训 ==", flush=True)
CACHE = ENGINEERING_DIR / "data" / "denoised_cache"   # s4b_cache_denoise.py 预计算的 NLM 去噪结果
for name in ["clahe", "denoise"]:
    if name == "denoise":
        # 去噪结果已预计算 (与实时去噪同参数同算法), 训练直接读盘, 校验样本对齐
        cache_train = datasets.ImageFolder(str(CACHE), transform=tf_train)
        cache_eval = datasets.ImageFolder(str(CACHE), transform=tf_eval)
        assert len(cache_train) == len(targets), "缓存样本数不一致"
        assert (np.array(cache_train.targets) == targets).all(), "缓存样本顺序与原数据集不一致"
        tr_ds, va_ds, te_ds = cache_train, cache_eval, cache_eval
    else:
        fn = PRE_OPS[name]
        tr_ds = PreImageFolder(str(DATA_DIR), transform=tf_train, pre_fn=fn)
        va_ds = PreImageFolder(str(DATA_DIR), transform=tf_eval, pre_fn=fn)
        te_ds = PreImageFolder(str(DATA_DIR), transform=tf_eval, pre_fn=fn)
    modelB = run_train(Subset(tr_ds, idx_train), Subset(va_ds, idx_val), name)
    accB = test_acc(modelB, Subset(te_ds, idx_test))
    results["design_B_retrain"][name] = round(accB, 4)
    print(f"[B] 重训 {name} 测试 acc {accB:.4f}", flush=True)

# S3 原图基线 (重训口径)
results["design_B_retrain"]["none"] = round(float(json.load(open(S3_DIR / "metrics.json", encoding="utf-8"))["test_accuracy"]), 4)

# ---------------- 质量指标: SSIM / PSNR (测试集抽样 200 张) ----------------
print("== 质量指标 SSIM/PSNR ==", flush=True)
sample_idx = list(rng.choice(idx_test, size=min(200, len(idx_test)), replace=False))
quality = {name: {"ssim": [], "psnr": []} for name in PRE_OPS}
for i in sample_idx:
    path, _ = base_ds.samples[i]
    img = Image.open(path).convert("RGB").resize((128, 128))
    a01 = np.array(img).astype(np.float64) / 255.0
    for name, fn in PRE_OPS.items():
        if name == "denoise":
            # 与重训同一来源: 读预计算缓存而非实时计算
            cp = CACHE / Path(path).parent.name / Path(path).name
            b01 = np.array(Image.open(cp).convert("RGB")).astype(np.float64) / 255.0
        else:
            b01 = np.array(fn(img)).astype(np.float64) / 255.0
        quality[name]["ssim"].append(ssim_gray(a01, b01))
        quality[name]["psnr"].append(psnr(a01, b01))
quality_summary = {name: {"ssim_mean": round(float(np.mean(v["ssim"])), 4),
                          "psnr_mean": round(float(np.mean(v["psnr"])), 2)}
                   for name, v in quality.items()}
results["quality_ssim_psnr"] = quality_summary

with open(OUT_DIR / "results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

# ---------------- 汇总表 CSV ----------------
with open(OUT_DIR / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["预处理方式", "SSIM(均值)", "PSNR(dB,均值)", "设计A:推理端消融 acc", "设计B:全量重训 acc"])
    for name in ["none", "clahe", "denoise", "sharpen"]:
        label = {"none": "原图(基线)", "clahe": "CLAHE 光照校正", "denoise": "非局部均值去噪", "sharpen": "非锐化掩模锐化"}[name]
        q = quality_summary.get(name, {"ssim_mean": "-", "psnr_mean": "-"})
        w.writerow([label, q["ssim_mean"], q["psnr_mean"],
                    results["design_A_inference_side"].get(name, "-"),
                    results["design_B_retrain"].get(name, "-")])

# ---------------- 对比图板 (6 样例 x 4 处理) ----------------
pick = list(rng.choice(idx_test, size=6, replace=False))
fig, axes = plt.subplots(6, 4, figsize=(12, 18))
titles = ["原始图像", "CLAHE 光照校正", "非局部均值去噪", "非锐化掩模锐化"]
for r, i in enumerate(pick):
    path, _ = base_ds.samples[i]
    img = Image.open(path).convert("RGB").resize((128, 128))
    variants = [img] + [fn(img) for fn in PRE_OPS.values()]
    for c, (im, t) in enumerate(zip(variants, titles)):
        axes[r, c].imshow(im); axes[r, c].axis("off")
        if r == 0:
            axes[r, c].set_title(t, fontsize=12)
        lab = CLASSES[base_ds.targets[i]]
        axes[r, c].text(2, 122, lab, color="yellow", fontsize=9,
                        bbox=dict(facecolor="black", alpha=0.5))
fig.suptitle("预处理效果对比 (测试集抽样, 左上角黄标为数据集标签)", fontsize=13)
fig.tight_layout(); fig.savefig(OUT_DIR / "preprocess_panel.png", dpi=150); plt.close(fig)

print("\n汇总:")
print(json.dumps(results, ensure_ascii=False, indent=2))
print(f"\n产出目录: {OUT_DIR}")
print("S4_PREPROCESS_DONE")
