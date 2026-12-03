"""
线上推理演示 (Real-time Bank Check Visual Risk Inspection Demo)
-----------------------------------------------------------------
模拟手机银行 App 拍照上传支票后，CNN 风控网关如何实时给出：
1. 最可能的质检类别与置信度
2. 4 个类别的完整概率分布
3. 银行风控决策路由（自动入账 / 高危拦截 / 退回补件 / 低于阈值转人工复核）
"""

from pathlib import Path
from typing import Dict

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from configs.config import (
    CLASS_CN_DESC,
    CLASS_NAMES,
    IMAGE_DIR,
    MANUAL_REVIEW_THRESHOLD,
    METADATA_PATH,
    OUTPUT_DIR,
)
from src.dataset import build_transforms
from src.models import build_cnn_model


def route_banking_decision(pred_label: str, confidence: float) -> str:
    if confidence < MANUAL_REVIEW_THRESHOLD:
        return f"转人工复核 (置信度 {confidence:.1%} < 风控阈值 {MANUAL_REVIEW_THRESHOLD:.0%})"
    if pred_label == "valid_clear":
        return "通过 -> 进入 OCR 金额核对与自动入账流程"
    if pred_label == "tampered_erasure":
        return "高危风控拦截！疑似涂改欺诈，冻结入账并触发反欺诈告警"
    if pred_label == "missing_seal":
        return "退回补件：提示客户缺少有效红章或手写签名"
    return "提示重拍：图像模糊或反光严重，请重新对焦拍摄"


def predict_single_check(
    image_path: Path,
    model: torch.nn.Module,
    transform,
    device: torch.device,
) -> Dict:
    with Image.open(image_path) as img:
        tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    pred_idx = int(probs.argmax())
    pred_label = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])
    return {
        "pred_label": pred_label,
        "confidence": confidence,
        "probs": {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))},
        "decision": route_banking_decision(pred_label, confidence),
    }


def run_serving_demo() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, _ = build_cnn_model(backbone="resnet18", pretrained=False, dropout=0.2)
    ckpt_path = OUTPUT_DIR / "exp3_transfer_resnet18_best.pt"
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    eval_tf = build_transforms(use_augmentation=False)
    df = pd.read_csv(METADATA_PATH)
    test_df = df[df["split"] == "test"]

    print("\n" + "=" * 78)
    print("银行移动端支票实时视觉风控推理演示 (ResNet-18 Transfer Model)")
    print("=" * 78)

    for cname in CLASS_NAMES:
        row = test_df[test_df["label_name"] == cname].iloc[0]
        res = predict_single_check(IMAGE_DIR / row["image_rel_path"], model, eval_tf, device)
        print(f"\n样本 [{row['image_rel_path']}] | 真实标签: {cname} ({CLASS_CN_DESC[cname]})")
        print(f"  -> 模型预测: {res['pred_label']} (置信度 {res['confidence']:.2%})")
        print(f"  -> 风控决策: {res['decision']}")


if __name__ == "__main__":
    run_serving_demo()
