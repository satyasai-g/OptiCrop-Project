import os
from flask import Flask, render_template, request, send_from_directory, redirect, url_for

# Import our custom modules
import predict
import utils

app = Flask(__name__)

# Global model data holder
MODEL_DATA = None

def get_model_data():
    """
    Helper function to load the model data on-demand if it hasn't been loaded yet.
    """
    global MODEL_DATA
    if MODEL_DATA is None:
        MODEL_DATA = predict.load_model("model.pkl")
    return MODEL_DATA

@app.route('/')
def home():
    return render_template('index.html', active_page='home')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    model_data = get_model_data()
    
    # Check if model has been trained and saved
    if model_data is None:
        error_msg = "The model.pkl file is missing. Please run 'python train_model.py' to train and save the model before making predictions."
        return render_template('predict.html', active_page='predict', error_msg=error_msg, form_data=None)

    if request.method == 'POST':
        # Validate inputs
        is_valid, error_msg, values = utils.validate_input(request.form)
        
        if not is_valid:
            # Re-render form with validation errors and filled data
            return render_template('predict.html', active_page='predict', error_msg=error_msg, form_data=request.form)
        
        try:
            # Run prediction
            crop_name, confidence = predict.predict_crop(model_data, values)
            
            # Fetch crop explanation description
            description = utils.get_crop_description(crop_name)
            
            return render_template('result.html', 
                                   active_page='predict', 
                                   crop_name=crop_name, 
                                   confidence=confidence, 
                                   description=description, 
                                   form_data=request.form)
        except Exception as e:
            error_msg = f"An error occurred during prediction: {str(e)}"
            return render_template('predict.html', active_page='predict', error_msg=error_msg, form_data=request.form)
            
    # GET request: render empty form
    return render_template('predict.html', active_page='predict', form_data=None)

@app.route('/performance')
def performance():
    model_data = get_model_data()
    
    if model_data is None:
        # Fallback if model training has not been executed
        dummy_stats = {
            "total_records": "N/A",
            "features_count": "N/A",
            "classes_count": "N/A"
        }
        return render_template('performance.html', 
                               active_page='performance', 
                               metrics={}, 
                               best_model_name="N/A", 
                               silhouette_score=0.0, 
                               stats=dummy_stats)

    return render_template('performance.html', 
                           active_page='performance', 
                           metrics=model_data.get("metrics", {}), 
                           best_model_name=model_data.get("model_name", "N/A"), 
                           silhouette_score=model_data.get("silhouette_score_22", 0.0), 
                           stats=model_data.get("dataset_stats", {}))

@app.route('/about')
def about():
    return render_template('about.html', active_page='about')

# Custom route to serve generated plots from the plots/ directory
@app.route('/plots/<path:filename>')
def serve_plots(filename):
    plots_dir = os.path.abspath(os.path.join(app.root_path, 'plots'))
    return send_from_directory(plots_dir, filename)

if __name__ == '__main__':
    # Running on local development server
    print("[INFO] Starting Flask Development Server...")
    app.run(debug=True, host='127.0.0.1', port=5000)
