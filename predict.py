import pickle
import numpy as np
import os

def load_model(model_path="model.pkl"):
    """
    Loads the saved model, scaler, encoder, and metrics.
    """
    if not os.path.exists(model_path):
        print(f"[ERROR] Model file not found at {model_path}. Please run train_model.py first.")
        return None
    try:
        with open(model_path, "rb") as f:
            model_data = pickle.load(f)
        print(f"[INFO] Model '{model_data['model_name']}' loaded successfully.")
        return model_data
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return None

def predict_crop(model_data, input_values):
    """
    Makes a prediction using the input values: [N, P, K, temp, humidity, pH, rainfall].
    Returns:
    - crop_name (str): Recommended crop
    - confidence (float): Probability of the prediction (if model supports it)
    """
    if model_data is None:
        return "Model not loaded", 0.0
    
    # Extract components
    model = model_data["model"]
    scaler = model_data["scaler"]
    label_encoder = model_data["label_encoder"]
    
    # Reshape input for prediction: must be 2D array
    input_array = np.array(input_values).reshape(1, -1)
    
    # Scale input
    scaled_input = scaler.transform(input_array)
    
    # Run prediction
    prediction_encoded = model.predict(scaled_input)[0]
    crop_name = label_encoder.inverse_transform([prediction_encoded])[0]
    
    # Calculate confidence / probability if supported
    confidence = 100.0  # Default confidence
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(scaled_input)[0]
        confidence = float(np.max(probabilities) * 100)
    
    return crop_name, confidence
