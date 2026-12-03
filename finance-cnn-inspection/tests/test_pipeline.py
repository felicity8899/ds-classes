"""
Smoke tests for the financial CNN check inspection pipeline.
Run with: python -m unittest discover -s tests -v
"""

import shutil
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from configs.config import INPUT_IMAGE_SIZE, NUM_CLASSES
from src.data_checks import run_label_and_image_checks
from src.data_generator import generate_financial_dataset
from src.dataset import build_transforms, FinancialCheckDataset
from src.models import build_cnn_model


class TestFinanceCNNPipeline(unittest.TestCase):
    def test_data_checks_and_model_forward(self):
        tmp_dir = Path(__file__).resolve().parent / "_tmp_cnn_data"
        try:
            img_dir = tmp_dir / "images"
            meta_csv = tmp_dir / "metadata.csv"
            preview_png = tmp_dir / "preview.png"

            df = generate_financial_dataset(
                num_train=16,
                num_val=8,
                num_test=8,
                seed=7,
                image_dir=img_dir,
                metadata_path=meta_csv,
            )
            stats = run_label_and_image_checks(
                metadata_path=meta_csv,
                image_dir=img_dir,
                save_preview_path=preview_png,
            )
            self.assertEqual(stats["total_images"], 32)
            self.assertTrue(preview_png.exists())

            tf_aug = build_transforms(use_augmentation=True)
            ds = FinancialCheckDataset(df[df["split"] == "train"], image_dir=img_dir, transform=tf_aug)
            x, y = ds[0]
            self.assertEqual(x.shape, (3, INPUT_IMAGE_SIZE, INPUT_IMAGE_SIZE))
            self.assertIn(y, range(NUM_CLASSES))

            for backbone in ("resnet18", "mobilenet_v2"):
                model, _, _ = build_cnn_model(backbone=backbone, pretrained=False)
                out = model(x.unsqueeze(0))
                self.assertEqual(out.shape, (1, NUM_CLASSES))
                self.assertFalse(torch.isnan(out).any())
        finally:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)


if __name__ == "__main__":
    unittest.main()
