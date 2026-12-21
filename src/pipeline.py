import argparse
import json
from pathlib import Path
import numpy as np

from sklearn.dummy import DummyClassifier
from sklearn.metrics import ConfusionMatrixDisplay

from src.explain import explain_pipeline, save_beeswarm_plot
import matplotlib.pyplot as plt
from src.preprocessing import clean_data, load_data, split_features_target, split_train_test
from src.train import evaluate_model, save_model, train_pipeline


def run_pipeline(
    raw_data_path="data/raw/ai4i2020.csv",
    processed_data_path="data/processed/machine-failure.csv",
    model_output_path="models/xgboost_pipeline.joblib",
    report_dir="reports",
    skip_shap=False,
):
    cleaned = clean_data(load_data(raw_data_path))
    processed = Path(processed_data_path)
    processed.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(processed, index=False)

    X, y = split_features_target(cleaned)
    X_train, X_test, y_train, y_test = split_train_test(X, y)
    model = train_pipeline(X_train, y_train)
    baseline = DummyClassifier(strategy="prior").fit(X_train, y_train)
    report = {
        "split": {"random_state": 42, "train_rows": len(X_train),
                  "test_rows": len(X_test), "test_failures": int(y_test.sum())},
        "xgboost": evaluate_model(model, X_test, y_test),
        "baseline": evaluate_model(baseline, X_test, y_test),
    }
    report_dir = Path(report_dir)
    figures = report_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    (report_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    save_model(model, model_output_path)

    display = ConfusionMatrixDisplay(
        np.asarray(report["xgboost"]["confusion_matrix"]),
        display_labels=["No failure", "Failure"],
    )
    display.plot(cmap="Blues", colorbar=False, values_format="d")
    display.figure_.tight_layout()
    display.figure_.savefig(figures / "confusion_matrix.png", dpi=160)
    plt.close(display.figure_)
    if not skip_shap:
        save_beeswarm_plot(explain_pipeline(model, X_test), figures / "shap_beeswarm.png")
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the failure classifier.")
    parser.add_argument("--data", default="data/raw/ai4i2020.csv")
    parser.add_argument("--processed", default="data/processed/machine-failure.csv")
    parser.add_argument("--model", default="models/xgboost_pipeline.joblib")
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--skip-shap", action="store_true")
    args = parser.parse_args()
    run_pipeline(args.data, args.processed, args.model, args.report_dir, args.skip_shap)


if __name__ == "__main__":
    main()
