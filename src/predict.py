import argparse
from pathlib import Path

from src.preprocessing import load_data, validate_features
from src.train import load_model


def predict_csv(input_path, model_path, output_path):
    data = load_data(input_path)
    X = validate_features(data)
    model = load_model(model_path)
    result = data.assign(
        failure_probability=model.predict_proba(X)[:, 1],
        predicted_failure=model.predict(X),
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def main():
    parser = argparse.ArgumentParser(description="Predict machine failure from a CSV.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", default="models/xgboost_pipeline.joblib")
    parser.add_argument("--output", default="reports/predictions.csv")
    args = parser.parse_args()
    result = predict_csv(args.input, args.model, args.output)
    print(f"{len(result)} predictions saved to {args.output}")


if __name__ == "__main__":
    main()
