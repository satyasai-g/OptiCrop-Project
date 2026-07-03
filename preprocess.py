import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

def load_data(filepath):
    """
    Loads the Crop Recommendation dataset from a CSV file.
    """
    try:
        df = pd.read_csv(filepath)
        print(f"[INFO] Dataset loaded successfully from {filepath}")
        return df
    except Exception as e:
        print(f"[ERROR] Failed to load dataset: {e}")
        return None

def clean_data(df):
    """
    Performs data cleaning:
    1. Detects and handles missing values.
    2. Detects and removes duplicate entries.
    """
    if df is None:
        return None
    
    # Make a copy to avoid SettingWithCopyWarning
    df_clean = df.copy()
    
    # 1. Missing Value Detection
    missing_count = df_clean.isnull().sum().sum()
    print(f"[INFO] Missing values detected: {missing_count}")
    if missing_count > 0:
        print("[INFO] Handling missing values by dropping rows with NaNs...")
        df_clean = df_clean.dropna()
    else:
        print("[INFO] No missing values found in the dataset.")
        
    # 2. Duplicate Detection
    duplicate_count = df_clean.duplicated().sum()
    print(f"[INFO] Duplicate rows detected: {duplicate_count}")
    if duplicate_count > 0:
        print("[INFO] Removing duplicate rows...")
        df_clean = df_clean.drop_duplicates()
    else:
        print("[INFO] No duplicate rows found.")
        
    return df_clean

def preprocess_features(df):
    """
    Separates features and targets, scales features, and encodes target labels.
    Returns:
    - X_scaled: Scaled feature matrix
    - y_encoded: Encoded target array
    - scaler: Fitted StandardScaler instance
    - label_encoder: Fitted LabelEncoder instance
    """
    # Separate features and label
    X = df.drop('label', axis=1)
    y = df['label']
    
    # Initialize Scaler and Encoder
    scaler = StandardScaler()
    label_encoder = LabelEncoder()
    
    # Fit and transform
    X_scaled = scaler.fit_transform(X)
    y_encoded = label_encoder.fit_transform(y)
    
    print("[INFO] Features scaled using StandardScaler.")
    print(f"[INFO] Target labels encoded. Number of classes: {len(label_encoder.classes_)}")
    
    return X_scaled, y_encoded, scaler, label_encoder
