# Telco Customer Churn Prediction Project

This project focuses on predicting customer churn using historical Telco customer data. It includes data exploration, preprocessing, model training, SHAP interpretability, and a interactive Streamlit dashboard for end-user interaction.

## Project Structure

```text
churn-prediction/
├── data/
│   ├── raw/                # original Telco_Customer_Churn.csv
│   └── processed/          # cleaned & feature-engineered data
├── notebooks/
│   ├── 01_eda.ipynb        # Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb # Data cleaning and transformation pipeline
│   ├── 03_modeling.ipynb   # Model training, hyperparameter tuning & evaluation
│   └── 04_shap_interpretability.ipynb # Model interpretability with SHAP
├── src/
│   ├── preprocessing.py    # Python functions for preprocessing
│   ├── train.py            # Model training script
│   ├── evaluate.py         # Model evaluation script
│   └── predict.py          # Inference script
├── models/
│   └── best_model.pkl      # Saved best performing model artifact
├── app.py                  # Streamlit application
├── requirements.txt        # Project dependencies
├── Dockerfile              # Docker containerization config
├── .dockerignore           # Exclusions for Docker build context
├── .gitignore              # Git ignore rules
└── README.md               # Project documentation
```

## Setup Instructions

### Local Development Setup

1. **Clone the repository:**
   ```bash
   git clone <repository_url>
   cd churn-prediction
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/Scripts/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit Dashboard:**
   ```bash
   streamlit run app.py
   ```

### Docker Setup

1. **Build the image:**
   ```bash
   docker build -t churn-prediction-app .
   ```

2. **Run the container:**
   ```bash
   docker run -p 8501:8501 churn-prediction-app
   ```
