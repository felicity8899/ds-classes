"""
Smoke tests to verify feature processing, model shapes, and <UNK> handling.
Run with: python -m unittest discover -s tests
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from configs.config import NUMERICAL_COLS
from src.data_generator import generate_dataset
from src.features import WideDeepFeatureProcessor
from src.models import DeepModel, WideAndDeepModel, WideModel


class TestWideAndDeepPipeline(unittest.TestCase):
    def test_feature_processor_and_models(self):
        # Generate small in-memory DataFrame cleanly via temporary path
        tmp_csv = Path(__file__).resolve().parent / "_tmp_test_data.csv"
        try:
            df = generate_dataset(num_samples=600, seed=123, save_path=tmp_csv)
            train_df = df.iloc[:400].reset_index(drop=True)
            test_df = df.iloc[400:].reset_index(drop=True)

            # Inject an unseen category in test_df to verify <UNK> fallback
            test_df.loc[0, "app_id"] = "app_unseen_999"
            test_df.loc[0, "city_tier"] = "Tier99"

            proc = WideDeepFeatureProcessor()
            proc.fit(train_df)
            feats = proc.transform(test_df)

            self.assertEqual(feats["deep_cat"].shape[0], len(test_df))
            self.assertEqual(feats["num_features"].shape, (len(test_df), len(NUMERICAL_COLS)))

            wide_sparse = torch.tensor(feats["wide_sparse"], dtype=torch.long)
            deep_cat = torch.tensor(feats["deep_cat"], dtype=torch.long)
            num_feats = torch.tensor(feats["num_features"], dtype=torch.float32)

            m_wide = WideModel(proc.wide_vocab_size, proc.num_numerical_features)
            m_deep = DeepModel(proc.deep_vocab_sizes, proc.num_numerical_features)
            m_wd = WideAndDeepModel(proc.wide_vocab_size, proc.deep_vocab_sizes, proc.num_numerical_features)

            for m in (m_wide, m_deep, m_wd):
                out = m(wide_sparse, deep_cat, num_feats)
                self.assertEqual(out.shape, (len(test_df),))
                self.assertFalse(torch.isnan(out).any())

            total, w_l, d_l = m_wd.forward_with_breakdown(wide_sparse, deep_cat, num_feats)
            self.assertTrue(torch.allclose(total, w_l + d_l, atol=1e-5))
        finally:
            if tmp_csv.exists():
                tmp_csv.unlink()


if __name__ == "__main__":
    unittest.main()
