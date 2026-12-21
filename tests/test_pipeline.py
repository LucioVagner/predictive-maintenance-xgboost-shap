import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.predict import predict_csv
from src.preprocessing import FEATURE_COLUMNS, split_features_target, validate_features
from src.train import evaluate_model, load_model, save_model, train_pipeline


def sample_data():
    return pd.DataFrame({
        "Type": ["H", "L", "M"] * 20,
        "Air temperature [K]": np.arange(60) + 290,
        "Process temperature [K]": np.arange(60) + 300,
        "Rotational speed [rpm]": np.arange(60) + 1400,
        "Torque [Nm]": np.arange(60) + 5,
        "Tool wear [min]": np.arange(60),
        "Machine failure": [0] * 40 + [1] * 20,
        "TWF": [0] * 60,
    })


class PipelineTests(unittest.TestCase):
    def test_columns_exclude_target_and_failure_flags(self):
        X, y = split_features_target(sample_data())
        self.assertEqual(list(X.columns), FEATURE_COLUMNS)
        self.assertEqual(int(y.sum()), 20)

    def test_missing_column(self):
        with self.assertRaises(ValueError):
            validate_features(sample_data().drop(columns=["Torque [Nm]"]))

    def test_nonfinite(self):
        frame = sample_data()
        frame["Torque [Nm]"] = np.nan
        with self.assertRaises(ValueError):
            validate_features(frame)

    def test_invalid_target(self):
        frame = sample_data()
        frame.loc[0, "Machine failure"] = 2
        with self.assertRaises(ValueError):
            split_features_target(frame)

    def test_serialized_pipeline_and_raw_prediction(self):
        X, y = split_features_target(sample_data())
        pipeline = train_pipeline(X, y, n_estimators=10)
        scores = evaluate_model(pipeline, X, y)
        self.assertEqual(sum(map(sum, scores["confusion_matrix"])), len(X))
        raw = X.iloc[:3].copy()
        raw.loc[raw.index[0], "Type"] = "new-category"
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            model = folder / "model.joblib"
            raw.to_csv(folder / "input.csv", index=False)
            save_model(pipeline, model)
            result = predict_csv(folder / "input.csv", model, folder / "output.csv")
            np.testing.assert_allclose(
                result["failure_probability"], load_model(model).predict_proba(raw)[:, 1]
            )
            self.assertTrue((folder / "output.csv").exists())


if __name__ == "__main__":
    unittest.main()
