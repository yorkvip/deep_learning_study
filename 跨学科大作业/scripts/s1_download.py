"""S1: 下载 NIH 疟疾血涂片数据集 (Kaggle: iarunava/cell-images-for-detecting-malaria)"""
import os, sys

# OpenMP 双库冲突兜底: 先 numpy 后 torch, 并设 KMP 变量
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

KAGGLE_SLUG = "iarunava/cell-images-for-detecting-malaria"
ENGINEERING_DIR = r"D:\python\深度学习！\跨学科大作业"

os.environ["KAGGLEHUB_CACHE"] = os.path.join(ENGINEERING_DIR, "data", "kagglehub")

def main():
    import kagglehub
    print(f"开始下载 {KAGGLE_SLUG} ...", flush=True)
    path = kagglehub.dataset_download(KAGGLE_SLUG)
    print(f"下载完成, 数据集路径: {path}", flush=True)

    # 校验目录结构
    for root, dirs, files in os.walk(path):
        n_img = sum(1 for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg')))
        if n_img > 0:
            rel = os.path.relpath(root, path)
            print(f"  {rel}: {n_img} 张图像", flush=True)
    print("S1_DOWNLOAD_DONE", flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"下载失败: {type(e).__name__}: {e}", flush=True)
        sys.exit(1)
