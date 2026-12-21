from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import shap


def compute_shap_values(model, X_encoded, feature_names=None):
    values = shap.TreeExplainer(model)(np.asarray(X_encoded))
    if feature_names is not None:
        values.feature_names = list(feature_names)
    return values


def explain_pipeline(pipeline, X, max_rows=1000):
    sample = X.sample(n=min(len(X), max_rows), random_state=42)
    preprocessor = pipeline.named_steps["preprocessor"]
    names = preprocessor.get_feature_names_out()
    return compute_shap_values(
        pipeline.named_steps["model"], preprocessor.transform(sample), names
    )


def save_beeswarm_plot(shap_values, output_path, max_display=8):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shap.plots.beeswarm(shap_values, max_display=max_display, show=False)
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()
