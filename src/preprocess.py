"""
preprocess.py
-------------
Phase 3 : Load, clean, encode, scale, and split the dataset.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "dataset.csv")


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV."""
    df = pd.read_csv(path, sep=";")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates, strip column name spaces."""
    df = df.copy()
    df.columns = df.columns.str.strip().str.replace(" ", "_").str.lower()
    df.drop_duplicates(inplace=True)
    df.dropna(inplace=True)
    return df


def encode_target(df: pd.DataFrame, target_col: str = "target") -> pd.DataFrame:
    """Encode the target column to integers."""
    df = df.copy()
    le = LabelEncoder()
    df[target_col] = le.fit_transform(df[target_col])
    print(f"Classes: {list(le.classes_)}  →  {list(range(len(le.classes_)))}")
    return df, le


def split_and_scale(df: pd.DataFrame, target_col: str = "target", test_size: float = 0.2):
    """Split into train/test and apply StandardScaler to features."""
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    print(f"Train size: {X_train_scaled.shape} | Test size: {X_test_scaled.shape}")
    return X_train_scaled, X_test_scaled, y_train.values, y_test.values, scaler


if __name__ == "__main__":
    df = load_data()
    print("Raw shape:", df.shape)
    df = clean_data(df)
    print("Clean shape:", df.shape)
    df, le = encode_target(df)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(df)
    print("Preprocessing complete.")
