
import numpy as np
import pandas as pd
import argparse
import os
from sklearn.model_selection import train_test_split as split
import sys
import subprocess

subprocess.check_call([sys.executable, "-m", "pip", "install", "rdkit"])

from rdkit import Chem
from rdkit.Chem import AllChem


parsor = argparse.ArgumentParser()

parsor.add_argument('--input_dir', type=str, default="/opt/ml/processing/input/raw/")
parsor.add_argument('--data_file', type=str, default='TgSS_enriched_cleaned.csv')
parsor.add_argument('--train_dir', type=str, default='/opt/ml/processing/output/train/')
parsor.add_argument('--validation_dir', type=str, default='/opt/ml/processing/output/validation/')
parsor.add_argument('--infer_dir', type=str, default='/opt/ml/processing/inference/input/') 

args, _ = parsor.parse_known_args() 

df = pd.read_csv(os.path.join(args.input_dir, args.data_file))

def smiles_to_morgan(smiles, radius=2, n_bits=2048):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    fp = AllChem.GetMorganFingerprintAsBitVect(
        mol,
        radius=radius,
        nBits=n_bits
    )
    return np.array(fp)

def clean():
    # Generate fingerprints
    features = []
    valid_idx = []

    for i, smi in enumerate(df["SMILES"]):
        fp = smiles_to_morgan(smi)
        if fp is not None:
            features.append(fp)
            valid_idx.append(i)

    # Build feature matrix
    X = pd.DataFrame(
        features,
        columns=[f"fp_{i}" for i in range(len(features[0]))]
    )

    # Align target
    y = df.loc[valid_idx, "Tg"].values

    data = pd.concat([X, pd.Series(y, name="y")], axis=1)

    is_nan = data.isna().any(axis=1)
    is_inf = np.isinf(data).any(axis=1)
    is_dup = data.duplicated(keep="first")

    mask = ~(is_nan | is_inf | is_dup)
    clean_data = data.loc[mask].reset_index(drop=True)

    return clean_data

def split_and_save(clean_data):

    train_data, val_test_data = split(clean_data, test_size=0.3, random_state=42)
    infer_data, val_data = split(val_test_data, test_size=0.5, random_state=42)
    train_data.to_csv(args.train_dir + "train.csv", index=False)
    val_data.to_csv(args.validation_dir + "val.csv", index=False)
    infer_data.to_csv(args.infer_dir + "infer.csv", index=False)

if __name__ == "__main__":
    clean_data = clean()
    split_and_save(clean_data)
  


