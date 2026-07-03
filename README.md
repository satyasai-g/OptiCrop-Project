# OptiCrop – Machine Learning Based Crop Recommendation System

OptiCrop is a Flask-based web application that recommends the most suitable crop for cultivation based on soil nutrients and environmental conditions. The system helps farmers make data-driven crop selection decisions to optimize crop yield and maximize agricultural productivity.

---

## 1. Project Objectives
- **Data-Driven Agriculture:** Replace traditional intuition-based farming with data-backed decisions.
- **Macronutrient Analysis:** Analyze soil Nitrogen (N), Phosphorus (P), and Potassium (K) parameters.
- **Climate Integration:** Evaluate atmospheric parameters like temperature, humidity, rainfall, and soil pH levels.
- **Supervised Classification:** Train and evaluate multiple machine learning classification algorithms to predict the best crop.
- **Interactive UI:** Provide an easy-to-use, responsive frontend for predictions and model performance visualization.

---

## 2. Technical Architecture
The application follows a structured data pipeline:
```
Crop_recommendation.csv (2,200 Rows)
         │
         ▼
    Data Loading
         │
         ▼
   Data Cleaning & Missing Value Handling (isnull().sum() -> dropna())
         │
         ▼
   Duplicate Detection & Removal (duplicated() -> drop_duplicates())
         │
         ▼
   Exploratory Data Analysis (Heatmaps & Class Counts)
         │
         ▼
   Feature Scaling (StandardScaler) & Label Encoding (LabelEncoder)
         │
         ▼
   Train/Test Split (80% Train, 20% Test)
         │
         ▼
   Train Supervised Classifiers & Unsupervised Clustering
    ├── Logistic Regression
    ├── K-Nearest Neighbors
    ├── Decision Tree
    ├── Random Forest
    └── K-Means Clustering (for Elbow Method & Silhouette analysis)
         │
         ▼
   Evaluate Performance (Accuracy, F1-Score, Confusion Matrix)
         │
         ▼
   Automatically Select Best Performing Model (Random Forest)
         │
         ▼
   Save Best Classifier & Scalers (model.pkl)
         │
         ▼
   Flask Web Application Backend
         │
         ▼
   Client-Side Input Validation -> Prediction Engine -> Result Page
```

---

## 3. Dataset Description
The model is trained on the standard agricultural dataset `Crop_recommendation.csv`, which contains 2,200 records.
### Features:
1. **N (Nitrogen):** Ratio of Nitrogen content in soil (mg/kg).
2. **P (Phosphorus):** Ratio of Phosphorus content in soil (mg/kg).
3. **K (Potassium):** Ratio of Potassium content in soil (mg/kg).
4. **temperature:** Temperature in Celsius (°C).
5. **humidity:** Relative humidity in percentage (%).
6. **ph:** pH value of the soil (0 to 14).
7. **rainfall:** Rainfall volume in mm.
8. **label:** The target crop category (22 unique crops, e.g., rice, maize, mango, banana, coffee, etc.).

---

## 4. Technologies Used
- **Language:** Python 3.10+
- **Backend Framework:** Flask
- **Machine Learning Library:** Scikit-Learn
- **Data Manipulation:** Pandas, NumPy
- **Visualizations:** Matplotlib, Seaborn
- **Frontend Design:** HTML, CSS, Bootstrap 5
- **Interactive Development:** Jupyter Notebook

---

## 5. Folder Structure
```
OptiCrop/
│
├── app.py                     # Flask web app controller
├── train_model.py             # Script to load data, train ML models, and output plots
├── preprocess.py              # Data cleaning, scaling, and encoding functions
├── predict.py                 # Loads model.pkl and handles predictions
├── utils.py                   # Input validation and crop descriptions
├── model.pkl                  # Serialized best model, scaler, and label encoder
├── Crop_recommendation.csv    # Crop recommendation dataset
├── requirements.txt           # Python library dependencies
├── README.md                  # Project documentation file
├── OptiCrop_Model_Training.ipynb # Jupyter notebook for viva presentations
│
├── templates/                 # HTML templates
│   ├── base.html              # Layout skeleton containing navbar and footer
│   ├── index.html             # Homepage template
│   ├── predict.html           # Prediction inputs form template
│   ├── result.html            # Prediction result details template
│   ├── performance.html      # Model metrics and training plots template
│   └── about.html             # Academic project description template
│
├── static/                    # Static assets
│   ├── css/
│   │   └── style.css          # Custom styling for green theme
│   └── js/
│       └── main.js            # Validation checks and loading spinner toggle
│
└── plots/                     # Generated charts and diagrams
    ├── heatmap.png            # Correlation heatmap
    ├── feature_importance.png # Random Forest feature importance
    ├── confusion_matrix.png   # Confusion matrix of best model
    ├── elbow_curve.png        # K-Means Elbow Curve
    └── accuracy_comparison.png# Bar chart comparing supervised models
```

---

## 6. Installation & Execution Steps

### 6.1. Virtual Environment Setup
First, navigate to the project directory and set up a virtual environment to manage dependencies:
```bash
# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1

# On Windows (CMD):
.\venv\Scripts\activate.bat

# On Linux/macOS:
source venv/bin/activate
```

### 6.2. Install Dependencies
Install all required libraries using `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 6.3. Model Training
To train the models and generate the `model.pkl` serialization alongside metric plots, run:
```bash
python train_model.py
```
This script will download `Crop_recommendation.csv` if it is missing, train the models, select the highest accuracy supervised model, save it, and write charts inside the `plots/` folder.

### 6.4. Run the Flask Web Application
Start the local development server:
```bash
python app.py
```
Open your browser and navigate to `http://127.0.0.1:5000/`.

---

## 7. Future Scope
- **IoT Sensor Integration:** Connect the system with hardware soil sensors (NPK sensors, soil moisture sensors) to fetch live data.
- **Fertilizer Recommendation:** Expand the ML pipeline to recommend specific fertilizers based on nutrient deficits.
- **Disease Detection:** Use computer vision models (CNNs) to analyze crop leaves and predict crop diseases in the same app.
- **Multilingual Support:** Add regional languages to make the web portal accessible to local farmers.
