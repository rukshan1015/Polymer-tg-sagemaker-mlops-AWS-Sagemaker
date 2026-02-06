import joblib
import pandas as pd
import numpy as np
import os
import argparse
import tarfile
import subprocess
import sys

try:
    import xgboost
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "xgboost==1.7.6"])


parser = argparse.ArgumentParser()
parser.add_argument('--model_dir', type=str, default='/opt/ml/processing/model')   # Path where model is copied to Docker container. Not the S3 path.
parser.add_argument('--input_data_dir', type=str, default='/opt/ml/processing/inference/input')
parser.add_argument('--output_data_dir', type=str, default='/opt/ml/processing/output')
parser.add_argument('--infer_file', type=str, default='infer.csv')
args, _ = parser.parse_known_args()

def model_fn(model_dir):
    """Load the model from the model directory."""
    model_tar = os.path.join(model_dir, "model.tar.gz")

    # Extract model.tar.gz if present
    if os.path.exists(model_tar):
        with tarfile.open(model_tar, "r:gz") as tar:
            tar.extractall(path=model_dir)

    

    model_path = os.path.join(model_dir, "model.joblib")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"model.joblib not found after extraction. Contents: {os.listdir(model_dir)}"
        )

    return joblib.load(model_path)

def input_fn(input_data_dir):
    """Load input data for inference."""
    data_path = os.path.join(input_data_dir, args.infer_file)
    data = pd.read_csv(data_path) 
    return data 

def predict_fn(input_data, model):
    """Make predictions using the loaded model."""

    if hasattr(input_data, "columns") and "y" in input_data.columns:  # removing y if present
        input_data = input_data.drop(columns=["y"])
    predictions = model.predict(input_data)
    predictions = np.round(predictions)  # rounding off to nearest integer
    predictions_df = pd.DataFrame(predictions, columns=['prediction (Tg)'])
    final_df = pd.concat([input_data.reset_index(drop=True), predictions_df], axis=1)
    return final_df

def output_fn(final_df, output_data_dir):
    """Save predictions to the output directory."""
    os.makedirs(output_data_dir, exist_ok=True)
    output_path = os.path.join(output_data_dir, "predictions_1.csv")
    final_df.to_csv(output_path, index=False)
    return output_path

if __name__ == "__main__":
    model = model_fn(args.model_dir)
    input_data = input_fn(args.input_data_dir)
    predictions = predict_fn(input_data, model)
    output_path = output_fn(predictions, args.output_data_dir)
    print(f"Predictions saved to {output_path}")

