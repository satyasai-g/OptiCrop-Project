import os
import urllib.request
import pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend to avoid GUI errors on server
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    confusion_matrix, classification_report, silhouette_score
)

# Import our custom preprocessing module
import preprocess

DATA_URL = "https://raw.githubusercontent.com/arzzahid66/Optimizing_Agricultural_Production/master/Crop_recommendation.csv"
DATA_PATH = "Crop_recommendation.csv"
PLOTS_DIR = "plots"
MODEL_PATH = "model.pkl"

def download_dataset():
    """
    Downloads the Crop Recommendation dataset if it does not exist.
    """
    if not os.path.exists(DATA_PATH):
        print(f"[INFO] Dataset not found. Downloading from {DATA_URL}...")
        try:
            urllib.request.urlretrieve(DATA_URL, DATA_PATH)
            print("[INFO] Dataset downloaded successfully.")
        except Exception as e:
            print(f"[ERROR] Failed to download dataset: {e}")
            raise e
    else:
        print("[INFO] Dataset already exists locally.")

def train_and_evaluate():
    # Make sure plots directory exists
    if not os.path.exists(PLOTS_DIR):
        os.makedirs(PLOTS_DIR)
        print(f"[INFO] Created directory: {PLOTS_DIR}")

    # 1. Download & Load Data
    download_dataset()
    df = preprocess.load_data(DATA_PATH)
    if df is None:
        print("[ERROR] Could not proceed. Data loading failed.")
        return

    # 2. Clean Data
    df_clean = preprocess.clean_data(df)
    
    # 3. Exploratory Data Analysis (EDA) - Generate Heatmap
    print("[INFO] Generating correlation heatmap...")
    plt.figure(figsize=(10, 8))
    # Select numeric features for correlation
    numeric_df = df_clean.drop('label', axis=1)
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
    plt.title("Correlation Heatmap of Soil & Environmental Conditions")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "heatmap.png"), dpi=100)
    plt.close()

    # 4. Preprocess features (Scale & Encode)
    X_scaled, y_encoded, scaler, label_encoder = preprocess.preprocess_features(df_clean)
    feature_names = list(df_clean.drop('label', axis=1).columns)

    # 5. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    print(f"[INFO] Split data: Train shape = {X_train.shape}, Test shape = {X_test.shape}")

    # 6. Train Supervised Models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42)
    }

    results = {}
    best_accuracy = 0.0
    best_model_name = ""
    best_model = None

    print("\n--- Training Supervised Models ---")
    for name, model in models.items():
        print(f"[INFO] Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted')
        rec = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        results[name] = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "confusion_matrix": confusion_matrix(y_test, y_pred),
            "class_report": classification_report(y_test, y_pred, target_names=label_encoder.classes_, output_dict=True),
            "class_report_str": classification_report(y_test, y_pred, target_names=label_encoder.classes_)
        }
        
        print(f"      Accuracy: {acc:.4f} | F1-Score: {f1:.4f}")
        
        # Save best model
        if acc > best_accuracy:
            best_accuracy = acc
            best_model_name = name
            best_model = model

    print(f"\n[INFO] Best Supervised Model: {best_model_name} with Accuracy: {best_accuracy:.4f}")

    # Save Best Model's Confusion Matrix
    print(f"[INFO] Generating Confusion Matrix for {best_model_name}...")
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        results[best_model_name]["confusion_matrix"], 
        annot=True, 
        fmt='d', 
        cmap='Greens',
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_
    )
    plt.title(f"Confusion Matrix - {best_model_name} (Best Model)")
    plt.ylabel("Actual Label")
    plt.xlabel("Predicted Label")
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrix.png"), dpi=100)
    plt.close()

    # Feature Importance (Random Forest)
    rf_model = models["Random Forest"]
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("[INFO] Generating Random Forest Feature Importance plot...")
    plt.figure(figsize=(8, 6))
    sns.barplot(x=importances[indices], y=[feature_names[i] for i in indices], palette='viridis')
    plt.title("Feature Importance - Random Forest")
    plt.xlabel("Relative Importance Score")
    plt.ylabel("Features")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "feature_importance.png"), dpi=100)
    plt.close()

    # Accuracy Comparison Plot
    print("[INFO] Generating Model Accuracy Comparison plot...")
    plt.figure(figsize=(8, 5))
    model_names = list(results.keys())
    accuracies = [results[m]["accuracy"] for m in model_names]
    sns.barplot(x=model_names, y=accuracies, palette='Set2')
    plt.ylim(0, 1.05)
    for i, v in enumerate(accuracies):
        plt.text(i, v + 0.01, f"{v*100:.2f}%", ha='center', fontweight='bold')
    plt.title("Model Accuracy Comparison")
    plt.ylabel("Accuracy Score")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "accuracy_comparison.png"), dpi=100)
    plt.close()

    # 7. Unsupervised Model: K-Means Clustering (for Elbow curve and WCSS plot)
    print("\n--- Running K-Means Clustering ---")
    wcss = []
    k_range = range(1, 11)
    for k in k_range:
        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)
        
    print("[INFO] Generating K-Means Elbow Curve...")
    plt.figure(figsize=(8, 5))
    plt.plot(k_range, wcss, marker='o', linestyle='--', color='g')
    plt.title("K-Means Elbow Method for Optimal Clusters")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("WCSS (Within-Cluster Sum of Squares)")
    plt.xticks(k_range)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "elbow_curve.png"), dpi=100)
    plt.close()

    # Calculate Silhouette Score for k=22 (since we have 22 crops/classes, let's compare clustering with labels)
    print("[INFO] Calculating Silhouette Score for k=22...")
    kmeans_22 = KMeans(n_clusters=22, init='k-means++', random_state=42, n_init=10)
    cluster_labels = kmeans_22.fit_predict(X_scaled)
    sil_score = silhouette_score(X_scaled, cluster_labels)
    print(f"[INFO] Silhouette Score for 22 clusters: {sil_score:.4f}")

    # 8. Save the best model, scaler, and label encoder
    print(f"\n[INFO] Saving best model and components to {MODEL_PATH}...")
    model_data = {
        "model": best_model,
        "model_name": best_model_name,
        "scaler": scaler,
        "label_encoder": label_encoder,
        "accuracy": best_accuracy,
        "metrics": results,
        "silhouette_score_22": sil_score,
        "features": feature_names,
        "dataset_stats": {
            "total_records": len(df_clean),
            "features_count": len(feature_names),
            "classes_count": len(label_encoder.classes_),
            "class_counts": df_clean['label'].value_counts().to_dict()
        }
    }
    
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model_data, f)
    
    print("[INFO] Model saving complete. Project assets generated successfully.")

if __name__ == "__main__":
    train_and_evaluate()
