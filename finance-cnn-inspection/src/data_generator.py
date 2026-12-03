"""
金融票据视觉数据生成器 (Financial Check & Voucher Image Generator)
-----------------------------------------------------------------
模拟真实银行移动端支票入账 / 财务报销审核场景的 4 类票据图像：
  0) valid_clear      : 正常合规清晰票据（框线、金额、签名、红章完整）
  1) tampered_erasure : 恶意涂改/PS篡改（金额或收款区存在涂抹覆盖、色差补丁或重影痕迹）
  2) missing_seal     : 缺章/缺签不合规票据（缺少银行红章或缺少手写签名）
  3) blurry_glare     : 拍摄模糊或强反光遮挡（高斯模糊 / 手机闪光灯反光白斑）

刻意加入真实业务中的“边界难样本”（如较淡的红章、轻微反光、小面积涂改），
这样既能拉开“从头训练 vs 数据增强 vs 迁移学习”的效果差距，也能在 Step 5 真实复盘错题！
"""

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

from configs.config import (
    CLASS_NAMES,
    CLASS_PROBS,
    CLASS_TO_IDX,
    IMAGE_DIR,
    METADATA_PATH,
    NUM_TEST,
    NUM_TRAIN,
    NUM_VAL,
    RAW_IMAGE_SIZE,
    SEED,
)


def _draw_signature(draw: ImageDraw.ImageDraw, rng: np.random.Generator, box: Tuple[int, int, int, int], ink_color: Tuple[int, int, int]) -> None:
    x0, y0, x1, y1 = box
    num_pts = 10
    xs = np.linspace(x0, x1, num_pts) + rng.uniform(-3, 3, size=num_pts)
    ys = rng.uniform(y0, y1, size=num_pts)
    pts = list(zip(xs.tolist(), ys.tolist()))
    draw.line(pts, fill=ink_color, width=int(rng.integers(1, 3)))


def _draw_red_stamp(base_img: Image.Image, rng: np.random.Generator, center: Tuple[int, int], faint: bool = False) -> Image.Image:
    """在票据上盖一枚半透明红色圆形银行印章。"""
    overlay = Image.new("RGBA", base_img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    cx, cy = center
    r = int(rng.integers(16, 22))
    alpha = int(rng.integers(95, 145)) if faint else int(rng.integers(165, 230))
    red = (int(rng.integers(175, 225)), int(rng.integers(25, 65)), int(rng.integers(25, 65)), alpha)

    d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=red, width=2)
    r_inner = r - 4
    d.ellipse((cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner), outline=red, width=1)
    # 印章内部星形/横线纹路
    d.line((cx - r + 5, cy, cx + r - 5, cy), fill=red, width=2)
    d.line((cx, cy - r + 6, cx, cy + r - 6), fill=red, width=1)

    combined = Image.alpha_composite(base_img.convert("RGBA"), overlay)
    return combined.convert("RGB")


def _render_single_check(label_name: str, rng: np.random.Generator, size: Tuple[int, int] = RAW_IMAGE_SIZE) -> Image.Image:
    w, h = size
    # 1. 证券防伪底纸色（米白 / 浅蓝 / 浅灰微偏色）
    paper_base = rng.choice(["cream", "blue", "mint"])
    if paper_base == "cream":
        bg = (int(rng.integers(236, 249)), int(rng.integers(232, 245)), int(rng.integers(218, 234)))
    elif paper_base == "blue":
        bg = (int(rng.integers(222, 238)), int(rng.integers(232, 246)), int(rng.integers(240, 252)))
    else:
        bg = (int(rng.integers(226, 240)), int(rng.integers(238, 248)), int(rng.integers(230, 242)))

    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    # 2. 防伪底纹细横线
    line_tint = (bg[0] - 14, bg[1] - 12, bg[2] - 10)
    for y in range(18, h - 18, 9):
        draw.line((10, y, w - 10, y), fill=line_tint, width=1)

    # 3. 票据外框与抬头栏
    border_col = (60, 75, 95)
    draw.rectangle((8, 10, w - 9, h - 10), outline=border_col, width=2)
    header_col = (40, 70, 120) if rng.random() > 0.4 else (55, 85, 75)
    draw.rectangle((12, 14, w - 13, 30), fill=header_col)
    # 银行抬头占位条
    draw.rectangle((18, 19, 75, 24), fill=(235, 240, 248))
    draw.rectangle((112, 19, w - 18, 24), fill=(210, 220, 235))

    # 4. 收款人行、日期行、金额框
    ink = (int(rng.integers(20, 50)), int(rng.integers(25, 55)), int(rng.integers(35, 70)))
    draw.line((18, 52, 98, 52), fill=(120, 125, 135), width=1)
    draw.line((20, 47, 88, 47), fill=ink, width=2)  # 收款人字迹条

    draw.line((18, 74, 96, 74), fill=(120, 125, 135), width=1)
    draw.line((20, 69, 80, 69), fill=ink, width=2)  # 大写金额字迹条

    # 右侧小写金额框
    amt_box = (104, 42, w - 16, 66)
    draw.rectangle(amt_box, outline=(80, 90, 110), fill=(250, 250, 252), width=1)
    # 模拟金额数字笔画
    for dx in range(110, w - 24, 7):
        top_y = int(rng.integers(48, 53))
        bot_y = int(rng.integers(56, 62))
        draw.line((dx, top_y, dx + 3, bot_y), fill=ink, width=2)

    # 5. 底部 MICR 磁码条纹
    for dx in range(18, w - 20, 6):
        bar_h = int(rng.integers(4, 8))
        draw.rectangle((dx, h - 22, dx + 3, h - 22 + bar_h), fill=(45, 45, 50))

    # 6. 按类别施加核心语义特征与真实难例扰动
    has_signature = True
    has_stamp = True
    faint_stamp = False

    if label_name == "valid_clear":
        # 约 18% 正常样本印章偏淡，增加挑战性
        faint_stamp = rng.random() < 0.18
    elif label_name == "missing_seal":
        # 75% 缺红章，25% 缺签名，或两者都缺
        if rng.random() < 0.75:
            has_stamp = False
        else:
            has_signature = False
            has_stamp = rng.random() < 0.35
    elif label_name == "tampered_erasure":
        # 在金额框或收款区施加“涂改补丁 / 异常色块 / 涂抹重影”
        patch_type = rng.choice(["whiteout", "ink_smudge", "mismatch_box"])
        if patch_type == "whiteout":
            px0 = int(rng.integers(105, 118))
            py0 = int(rng.integers(43, 50))
            px1 = px0 + int(rng.integers(22, 32))
            py1 = py0 + int(rng.integers(12, 18))
            draw.rectangle((px0, py0, px1, py1), fill=(255, 255, 255), outline=(185, 180, 170), width=1)
            # 在涂改液上用明显偏深/偏蓝黑的新墨水重写
            draw.line((px0 + 3, (py0 + py1) // 2, px1 - 3, (py0 + py1) // 2 - 2), fill=(10, 10, 140), width=3)
        elif patch_type == "ink_smudge":
            px0 = int(rng.integers(25, 65))
            py0 = int(rng.integers(42, 66))
            draw.rectangle((px0, py0, px0 + 30, py0 + 12), fill=(85, 88, 95))
            draw.line((px0 + 2, py0 + 6, px0 + 28, py0 + 6), fill=(15, 15, 20), width=3)
        else:
            # 金额区矩形贴片色差
            draw.rectangle((105, 43, w - 17, 65), fill=(215, 224, 210), outline=(130, 110, 95), width=2)
            draw.line((110, 54, w - 22, 54), fill=(150, 20, 20), width=2)

    # 绘制手写签名
    if has_signature:
        _draw_signature(draw, rng, (22, 92, 86, 116), ink_color=ink)
    else:
        # 仅保留空签名线
        draw.line((20, 114, 88, 114), fill=(130, 130, 140), width=1)

    # 盖银行红章
    if has_stamp:
        stamp_cx = int(rng.integers(104, 128))
        stamp_cy = int(rng.integers(92, 118))
        img = _draw_red_stamp(img, rng, center=(stamp_cx, stamp_cy), faint=faint_stamp)

    # 7. 如果是 blurry_glare，施加拍照模糊与/或闪光灯反光白斑
    if label_name == "blurry_glare":
        mode = rng.choice(["blur", "glare", "both"])
        if mode in ("blur", "both"):
            radius = float(rng.uniform(1.8, 3.0))
            img = img.filter(ImageFilter.GaussianBlur(radius=radius))
        if mode in ("glare", "both"):
            overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            od = ImageDraw.Draw(overlay)
            gx = int(rng.integers(40, 115))
            gy = int(rng.integers(45, 110))
            gr = int(rng.integers(24, 38))
            od.ellipse((gx - gr, gy - gr // 2, gx + gr, gy + gr // 2), fill=(255, 255, 255, 210))
            overlay = overlay.filter(ImageFilter.GaussianBlur(radius=6))
            img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    else:
        # 正常/其他类别也有极轻微的真实拍照倾斜、光照微扰与传感器噪点
        if rng.random() < 0.25:
            img = img.filter(ImageFilter.GaussianBlur(radius=0.55))

    # 8. 轻微旋转模拟手机斜拍 + 高斯传感器噪声
    angle = float(rng.uniform(-4.5, 4.5))
    img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=bg)

    arr = np.array(img, dtype=np.float32)
    # 光照亮度微调
    arr *= float(rng.uniform(0.90, 1.08))
    arr += rng.normal(0.0, 4.5, size=arr.shape)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def generate_financial_dataset(
    num_train: int = NUM_TRAIN,
    num_val: int = NUM_VAL,
    num_test: int = NUM_TEST,
    seed: int = SEED,
    image_dir: Path = IMAGE_DIR,
    metadata_path: Path = METADATA_PATH,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    image_dir.mkdir(parents=True, exist_ok=True)

    splits = [("train", num_train), ("val", num_val), ("test", num_test)]
    records = []

    for split_name, count in splits:
        split_dir = image_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        sampled_labels = rng.choice(CLASS_NAMES, size=count, p=CLASS_PROBS)

        for idx, label_name in enumerate(sampled_labels):
            img = _render_single_check(label_name, rng)
            rel_path = f"{split_name}/check_{idx:04d}.jpg"
            full_path = image_dir / rel_path
            img.save(full_path, format="JPEG", quality=90)

            records.append(
                {
                    "image_rel_path": rel_path,
                    "split": split_name,
                    "label_name": label_name,
                    "label_id": CLASS_TO_IDX[label_name],
                }
            )

    df = pd.DataFrame(records)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(metadata_path, index=False)

    print(f"[DataGenerator] 成功生成金融支票图像数据集: {metadata_path}")
    print(f"  - 总图片数: {len(df)} (Train={num_train}, Val={num_val}, Test={num_test})")
    for cname in CLASS_NAMES:
        cnt = int((df["label_name"] == cname).sum())
        print(f"  - {cname:<18s}: {cnt:4d} ({cnt / len(df):.1%})")
    return df


if __name__ == "__main__":
    generate_financial_dataset()
