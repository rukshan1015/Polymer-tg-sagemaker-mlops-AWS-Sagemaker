import argparse
import json
import os
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib

def load_data(channel_dir, filename) -> pd.DataFrame:
    file_path = os.path.join(channel_dir, filename)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found: {file_path}")
    return pd.read_csv(file_path)

def prepare_data(df: pd.DataFrame):
    X = df.drop(columns=["y"])
    y = df["y"]
    return X, y

def metric(y_true: pd.Series, y_pred: pd.Series) -> float:
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    print(f"MSE: {mse}, R2: {r2}, MAE: {mae}")
    return mse, r2, mae


def main():
    parser = argparse.ArgumentParser()
    # Sagemaker channel folders
    parser.add_argument('--train', type=str, default=os.environ.get('SM_CHANNEL_TRAIN'))
    parser.add_argument('--validation', type=str, default=os.environ.get('SM_CHANNEL_VALIDATION'))
    parser.add_argument('--model-dir', type=str, default=os.environ.get('SM_MODEL_DIR'))
    # Files
    parser.add_argument('--train-file', type=str, default='train.csv')
    parser.add_argument('--val-file', type=str, default='val.csv')

    # Hyperparameters
    parser.add_argument('--n-estimators', type=int, default=100)
    parser.add_argument('--max-depth', type=int, default=6) 
    parser.add_argument('--learning-rate', type=float, default=0.1)
    parser.add_argument('--random-state', type=int, default=42)
    # Scaler
    parser.add_argument('--use-scaler', type=lambda x: x.lower() == 'true', default=True)

    args, _ = parser.parse_known_args()

    # Load data
    train_df = load_data(args.train, args.train_file)
    val_df = load_data(args.validation, args.val_file)
    X_train, y_train = prepare_data(train_df)
    X_val, y_val = prepare_data(val_df)

    # Build model pipeline
    sc = StandardScaler() if args.use_scaler else "passthrough"
    model = XGBRegressor(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        random_state=args.random_state,
    )

    pipeline = Pipeline(steps=[
        ('scaler', sc) ,
        ('model', model)
    ])

    pipeline.fit(X_train, y_train)

    # Evaluate on test set

    y_pred = pipeline.predict(X_val)
    mse, r2, mae = metric(y_val, y_pred)

    # Save the model
    model_path = os.path.join(args.model_dir, "model.joblib")
    joblib.dump(pipeline, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    main()


