import os
import sys
sys.path.append(os.path.abspath("src"))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import shap

# Set page config
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon=None,
    layout="wide"
)

# Load CSS for premium look and feel with enhanced hover effects
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    
    /* Button Hover & Lift Animations */
    .stButton>button {
        background-color: #ff4b4b;
        color: white;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: bold;
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
        border: none;
    }
    .stButton>button:hover {
        background-color: #ff3333;
        color: white;
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(255, 75, 75, 0.3);
    }
    .stButton>button:active {
        transform: translateY(0);
        box-shadow: 0 4px 8px rgba(255, 75, 75, 0.2);
    }
    
    /* Cards (Metric Containers) Hover Effects */
    .metric-container {
        background-color: #1e293b;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        border-left: 5px solid;
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
        box-shadow: 0 2px 5px rgba(0, 0, 0, 0.15);
    }
    .metric-container:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 24px rgba(0, 0, 0, 0.3);
    }
    .low-risk {
        border-left-color: #10b981;
    }
    .low-risk:hover {
        border-left-color: #059669;
        box-shadow: 0 12px 24px rgba(16, 185, 129, 0.15);
    }
    .medium-risk {
        border-left-color: #f59e0b;
    }
    .medium-risk:hover {
        border-left-color: #d97706;
        box-shadow: 0 12px 24px rgba(245, 158, 11, 0.15);
    }
    .high-risk {
        border-left-color: #ef4444;
    }
    .high-risk:hover {
        border-left-color: #dc2626;
        box-shadow: 0 12px 24px rgba(239, 68, 68, 0.15);
    }
    
    /* Input Elements Hover (Dropdowns, Text Fields, Sliders) */
    div[data-baseweb="select"] {
        transition: all 0.25s ease;
    }
    div[data-baseweb="select"]:hover {
        border-color: #ff4b4b !important;
        box-shadow: 0 0 10px rgba(255, 75, 75, 0.15);
    }
    div[data-baseweb="input"] {
        transition: all 0.25s ease;
    }
    div[data-baseweb="input"]:hover {
        border-color: #ff4b4b !important;
        box-shadow: 0 0 10px rgba(255, 75, 75, 0.15);
    }
    
    /* Sidebar Settings Enhancement */
    section[data-testid="stSidebar"] {
        background-color: #0f172a !important; /* Lighter shade of slate for better visibility */
        border-right: 1px solid #1e293b;
    }
    
    /* Sidebar Header & Description */
    .sidebar-title {
        font-size: 1.6rem;
        font-weight: 800;
        color: #ffffff;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
        font-family: 'Outfit', sans-serif;
        background: linear-gradient(90deg, #ffffff 0%, #cbd5e1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .sidebar-description {
        font-size: 0.9rem;
        color: #94a3b8;
        margin-bottom: 1.5rem;
        line-height: 1.4;
    }
    
    /* Sidebar Labels Visibility */
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: #f1f5f9 !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }
    
    /* Input Fields text styling inside sidebar */
    section[data-testid="stSidebar"] input {
        color: #ffffff !important;
        font-size: 1.05rem !important;
        font-weight: 600 !important;
    }
    
    /* Sidebar numeric/text values in inputs */
    section[data-testid="stSidebar"] div[data-baseweb="input"] {
        background-color: #1e293b !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
    }
    section[data-testid="stSidebar"] div[data-baseweb="input"]:hover {
        border-color: #ff4b4b !important;
    }
    
    /* Selectbox styling inside sidebar */
    section[data-testid="stSidebar"] div[data-baseweb="select"] {
        background-color: #1e293b !important;
        border-radius: 8px !important;
    }
    section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background-color: transparent !important;
        color: #ffffff !important;
        font-weight: 600 !important;
    }
    
    /* Slider value text visibility */
    section[data-testid="stSidebar"] [data-testid="stThumbValue"] {
        font-size: 1.1rem !important;
        font-weight: 700 !important;
        color: #ff4b4b !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSliderTickBar"] div {
        color: #94a3b8 !important;
        font-weight: 500 !important;
    }
    
    /* Premium Threshold Card */
    .threshold-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1.5px solid #10b981;
        border-radius: 12px;
        padding: 1.2rem;
        margin: 1.2rem 0;
        text-align: center;
        box-shadow: 0 4px 20px rgba(16, 185, 129, 0.15);
        transition: all 0.3s ease;
    }
    .threshold-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(16, 185, 129, 0.25);
        border-color: #34d399;
    }
    .threshold-card.manual-mode {
        border-color: #f59e0b;
        box-shadow: 0 4px 20px rgba(245, 158, 11, 0.15);
    }
    .threshold-card.manual-mode:hover {
        border-color: #fbbf24;
        box-shadow: 0 8px 30px rgba(245, 158, 11, 0.25);
    }
    .threshold-header {
        color: #94a3b8;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 700;
    }
    .threshold-value {
        color: #10b981;
        font-size: 2.4rem;
        font-weight: 800;
        margin: 0.4rem 0;
        font-family: 'Outfit', sans-serif;
        text-shadow: 0 0 10px rgba(16, 185, 129, 0.3);
    }
    .threshold-card.manual-mode .threshold-value {
        color: #f59e0b;
        text-shadow: 0 0 10px rgba(245, 158, 11, 0.3);
    }
    .threshold-formula {
        color: #cbd5e1;
        font-size: 0.85rem;
        margin-top: 0.4rem;
        line-height: 1.4;
    }
    .threshold-formula span {
        font-family: 'Outfit', monospace;
        font-weight: bold;
        color: #38bdf8;
    }
    
    h1, h2, h3 {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Animated Title Style */
    @keyframes gradient-shift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes fade-slide-in {
        0% {
            opacity: 0;
            transform: translateY(12px);
        }
        100% {
            opacity: 1;
            transform: translateY(0);
        }
    }
    .animated-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(-45deg, #ff4b4b, #ff7e5f, #ffffff, #ff7e5f, #ff4b4b);
        background-size: 400% 400%;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: gradient-shift 10s ease infinite, fade-slide-in 0.8s cubic-bezier(0.25, 0.8, 0.25, 1);
        font-family: 'Outfit', sans-serif;
        margin-bottom: 0.5rem;
        display: inline-block;
    }
    
    /* Scroll Reveal Fade-in CSS */
    .scroll-reveal {
        opacity: 0 !important;
        transform: translateY(20px) !important;
        transition: opacity 0.8s cubic-bezier(0.25, 0.8, 0.25, 1), transform 0.8s cubic-bezier(0.25, 0.8, 0.25, 1) !important;
        will-change: opacity, transform;
    }
    .scroll-reveal.visible {
        opacity: 1 !important;
        transform: translateY(0) !important;
    }
    
    /* Economics container and cards styling */
    .economics-container {
        background-color: #1e293b;
        border-radius: 12px;
        padding: 1.2rem;
        margin: 1rem 0;
        border: 1px solid #334155;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .economics-header {
        font-size: 1.1rem;
        font-weight: 700;
        padding: 0.6rem 1rem;
        border-radius: 8px;
        margin-bottom: 1rem;
        text-align: center;
        font-family: 'Outfit', sans-serif;
    }
    .recommendation-send {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .recommendation-skip {
        background-color: rgba(148, 163, 184, 0.15);
        color: #94a3b8;
        border: 1px solid rgba(148, 163, 184, 0.3);
    }
    .economics-grid {
        display: flex;
        gap: 0.8rem;
        justify-content: space-between;
        flex-wrap: wrap;
    }
    .economics-card {
        flex: 1;
        min-width: 120px;
        background-color: #0f172a;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 0.8rem;
        text-align: center;
        transition: all 0.25s ease;
    }
    .economics-card:hover {
        transform: translateY(-2px);
        border-color: #ff4b4b;
    }
    .econ-label {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 600;
        margin-bottom: 0.3rem;
    }
    .econ-value {
        font-size: 1.25rem;
        font-weight: 700;
        font-family: 'Outfit', sans-serif;
    }
    .cost-do-nothing .econ-value {
        color: #ef4444; /* red for potential cost/loss */
    }
    .cost-target .econ-value {
        color: #3b82f6; /* blue for targeting cost */
    }
    .net-benefit.positive {
        border-color: rgba(16, 185, 129, 0.4);
        background-color: rgba(16, 185, 129, 0.05);
    }
    .net-benefit.positive .econ-value {
        color: #10b981; /* glowing green for positive net benefit */
        text-shadow: 0 0 8px rgba(16, 185, 129, 0.2);
    }
    .net-benefit.negative {
        border-color: rgba(239, 68, 68, 0.4);
        background-color: rgba(239, 68, 68, 0.05);
    }
    .net-benefit.negative .econ-value {
        color: #ef4444; /* red for negative benefit */
        text-shadow: 0 0 8px rgba(239, 68, 68, 0.2);
    }
    
    /* SVG containers for Matplotlib plots */
    .svg-container {
        width: 100%;
        overflow: hidden;
    }
    .svg-container svg {
        width: 100% !important;
        height: auto !important;
    }
    
    /* Streamlit Tabs Custom Premium Styling */
    .stTabs [data-baseweb="tab-list"] {
        background-color: transparent !important;
        border: none !important;
        padding: 0.4rem 0 !important;
        margin-bottom: 1.5rem !important;
        gap: 0.5rem !important;
    }
    
    .stTabs [data-baseweb="tab"] {
        font-size: 1.2rem !important;
        font-weight: 700 !important;
        color: #94a3b8 !important;
        padding: 0.8rem 1.5rem !important;
        border-radius: 8px !important;
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1) !important;
        border: none !important;
        background-color: transparent !important;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        color: #ffffff !important;
        background-color: rgba(255, 75, 75, 0.1) !important;
    }
    
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        color: #ffffff !important;
        background-color: #ff4b4b !important;
        box-shadow: 0 4px 15px rgba(255, 75, 75, 0.3) !important;
    }
    
    .stTabs [data-baseweb="tab"] p {
        font-size: 1.2rem !important;
        font-weight: 700 !important;
        margin: 0 !important;
    }
    
    .stTabs [data-baseweb="tab"][aria-selected="true"] p {
        color: #ffffff !important;
    }
    
    .stTabs [data-baseweb="tab"][aria-selected="false"] p {
        color: #94a3b8 !important;
    }
    
    .stTabs [data-baseweb="tab"]:hover p {
        color: #ffffff !important;
    }
    
    /* Remove the default red underline beneath tabs */
    .stTabs [data-baseweb="tab-highlight"] {
        background-color: transparent !important;
    }
    
    /* Hide the header anchor/chain link icons globally */
    div[data-testid="StyledLinkIconContainer"] {
        display: none !important;
    }
</style>
""",unsafe_allow_html=True)

MODEL_PATH = os.path.join("models", "best_model.pkl")
DATA_PATH = os.path.join("data", "raw", "WA_Fn-UseC_-Telco-Customer-Churn.csv")

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)

@st.cache_data
def get_background_sample():
    if not os.path.exists(DATA_PATH):
        return None
    df = pd.read_csv(DATA_PATH)
    # Return a random sample of 100 rows (without target Churn) for SHAP background
    if 'Churn' in df.columns:
        df = df.drop(columns=['Churn'])
    return df.sample(100, random_state=42)

def generate_shap_plot(pipeline, input_df, sample_df):
    """
    Generates a SHAP contribution plot for a single prediction instance.
    """
    from sklearn.pipeline import Pipeline
    # Dynamically build preprocessor containing all steps except resampler and classifier
    preprocessor_steps = [step for step in pipeline.steps if step[0] not in ['classifier', 'smote']]
    preprocessor = Pipeline(preprocessor_steps)
    
    classifier = pipeline.named_steps['classifier']
    
    # Preprocess inputs
    X_input_trans = preprocessor.transform(input_df)
    X_sample_trans = preprocessor.transform(sample_df)
    
    # Retrieve feature names from ColumnTransformer
    col_transformer = pipeline.named_steps['encoder_scaler']
    num_cols = col_transformer.transformers_[0][2]
    cat_encoder = col_transformer.transformers_[1][1]
    cat_cols = col_transformer.transformers_[1][2]
    cat_names = cat_encoder.get_feature_names_out(cat_cols)
    feature_names = list(num_cols) + list(cat_names)
    
    # Create explainer
    model_type = type(classifier).__name__
    if 'RandomForest' in model_type or 'LGBM' in model_type or 'XGB' in model_type or 'DecisionTree' in model_type:
        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer.shap_values(X_input_trans)
    else:
        explainer = shap.Explainer(classifier, X_sample_trans)
        shap_values = explainer(X_input_trans)
        
    # Standardize SHAP values array shape
    if isinstance(shap_values, list):
        shap_vals = shap_values[1][0] if len(shap_values) > 1 else shap_values[0][0]
    elif len(shap_values.shape) == 3:
        shap_vals = shap_values[0, :, 1]
    elif len(shap_values.shape) == 2:
        shap_vals = shap_values[0]
    else:
        shap_vals = shap_values.values[0] if hasattr(shap_values, 'values') else shap_values[0]
        
    # Sort top 10 contributing features
    sorted_idx = np.argsort(np.abs(shap_vals))[::-1][:10]
    top_vals = shap_vals[sorted_idx]
    top_names = [feature_names[i] for i in sorted_idx]
    
    # Generate matplotlib bar chart using backend-independent Figure
    from matplotlib.figure import Figure
    fig = Figure(figsize=(6, 4.5))
    ax = fig.subplots()
    colors = ['#ef4444' if v > 0 else '#3b82f6' for v in top_vals]
    y_pos = np.arange(len(top_vals))
    ax.barh(y_pos, top_vals, color=colors, align='center', height=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_names, fontsize=10)
    ax.invert_yaxis()  # top-down
    ax.set_xlabel('SHAP Value (Impact on Prediction)', fontsize=10)
    ax.set_title('Top 10 Feature Contributions to Prediction', fontsize=12, fontweight='bold')
    ax.grid(axis='x', linestyle='--', alpha=0.5)
    fig.tight_layout()
    return fig

def generate_cost_comparison_chart(cost_none, cost_std, cost_opt, decision_threshold):
    """
    Generates a dark-themed matplotlib bar chart comparing total costs.
    """
    from matplotlib.figure import Figure
    fig = Figure(figsize=(6, 3.5))
    ax = fig.subplots()
    scenarios = ['Do Nothing', 'Standard (0.50)', f'Optimized ({decision_threshold:.2f})']
    costs = [cost_none, cost_std, cost_opt]
    
    # Dark theme styling
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#1e293b')
    ax.spines['bottom'].set_color('#cccccc')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#cccccc')
    ax.tick_params(colors='#ffffff', which='both')
    ax.yaxis.label.set_color('#ffffff')
    ax.xaxis.label.set_color('#ffffff')
    ax.title.set_color('#ffffff')
    
    bars = ax.bar(scenarios, costs, color=['#ef4444', '#f59e0b', '#10b981'], width=0.5)
    
    # Add values on top of bars
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'${height:,.0f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', color='#ffffff', fontweight='bold')
                    
    ax.set_ylabel('Total Cost ($)', fontsize=10)
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    fig.tight_layout()
    return fig

# Title area
st.markdown('<div class="animated-title">Customer Churn Prediction Dashboard</div>', unsafe_allow_html=True)
st.write("Leverage advanced machine learning and SHAP interpretability to predict and understand customer churn risk.")

# Sidebar Business Economics Parameters
st.sidebar.markdown('<div class="sidebar-title">Business Economics Settings</div>', unsafe_allow_html=True)
st.sidebar.markdown('<div class="sidebar-description">Configure financial parameters for the customer retention campaign to optimize predictions.</div>', unsafe_allow_html=True)

clv = st.sidebar.number_input(
    "Avg Customer Lifetime Value (CLV in $)", 
    min_value=10.0, 
    max_value=100000.0, 
    value=1000.0, 
    step=50.0, 
    format="%.2f"
)

retention_cost = st.sidebar.number_input(
    "Retention Offer Cost (C_R in $)", 
    min_value=1.0, 
    max_value=10000.0, 
    value=100.0, 
    step=10.0, 
    format="%.2f"
)

acceptance_rate_percent = st.sidebar.slider(
    "Retention Acceptance Rate (α)", 
    min_value=1, 
    max_value=100, 
    value=50, 
    step=5
)
acceptance_rate = acceptance_rate_percent / 100.0

# Calculate optimal threshold
if clv > 0 and acceptance_rate > 0:
    optimal_threshold = retention_cost / (acceptance_rate * clv)
else:
    optimal_threshold = 0.50

# Clamp optimal threshold between 0.01 and 0.99
optimal_threshold = min(max(optimal_threshold, 0.01), 0.99)

threshold_mode = st.sidebar.selectbox(
    "Threshold Selection Mode", 
    ["Optimal Threshold (p*)", "Manual Threshold"],
    key="threshold_selection_mode"
)

if threshold_mode == "Optimal Threshold (p*)":
    decision_threshold = optimal_threshold
    st.sidebar.markdown(f"""
    <div class="threshold-card">
        <div class="threshold-header">Optimal Threshold (p*)</div>
        <div class="threshold-value">{optimal_threshold:.3f}</div>
        <div class="threshold-formula">
            Calculated as:<br>
            <span>C<sub>R</sub> / (&alpha; &times; CLV)</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    decision_threshold = st.sidebar.slider(
        "Manual Decision Threshold", 
        min_value=0.01, 
        max_value=0.99, 
        value=0.50, 
        step=0.01
    )
    st.sidebar.markdown(f"""
    <div class="threshold-card manual-mode">
        <div class="threshold-header">Manual Target Threshold</div>
        <div class="threshold-value">{decision_threshold:.3f}</div>
        <div class="threshold-formula">
            Custom user-defined classification boundary
        </div>
    </div>
    """, unsafe_allow_html=True)

pipeline = load_model()
sample_df = get_background_sample()

if pipeline is None:
    st.error("No trained model found! Please make sure to run `python src/train.py` first to train the model and save it to `models/best_model.pkl`.")
    st.stop()

# Create tabs for Single and Batch prediction
tab1, tab2 = st.tabs(["Single Customer Prediction", "Batch Inference (CSV Upload)"])

with tab1:
    st.subheader("Enter Customer Details", anchor=False)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Demographics", anchor=False)
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.selectbox("Senior Citizen (Age >= 65)", ["No", "Yes"])
        partner = st.selectbox("Has Partner", ["No", "Yes"])
        dependents = st.selectbox("Has Dependents", ["No", "Yes"])
        
    with col2:
        st.subheader("Services Subscribed", anchor=False)
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
        
    with col3:
        st.subheader("Account & Contract", anchor=False)
        tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=12)
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=70.0)
        # Default TotalCharges as tenure * monthly_charges
        total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=float(tenure * monthly_charges))

    # Convert selectbox strings to matches for dataset
    senior_citizen_val = 1 if senior_citizen == "Yes" else 0

    # Build input DataFrame matching the original dataset features
    input_data = pd.DataFrame([{
        'gender': gender,
        'SeniorCitizen': senior_citizen_val,
        'Partner': partner,
        'Dependents': dependents,
        'tenure': tenure,
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': str(total_charges)  # Kept as string to simulate raw input to pipeline
    }])

    if st.button("Predict Churn Risk"):
        # Make predictions
        prob = pipeline.predict_proba(input_data)[0, 1]
        pred = 1 if prob >= decision_threshold else 0
        
        st.markdown("---")
        
        res_col1, res_col2 = st.columns([1, 1])
        
        with res_col1:
            st.subheader("Prediction Analysis", anchor=False)
            # Dynamic color and classification logic based on risk and decision threshold
            low_limit = 0.5 * decision_threshold
            if prob < low_limit:
                risk_class = "Low Risk"
                risk_color = "low-risk"
                risk_description = f"The customer is highly likely to stay (below {low_limit * 100:.1f}% risk). Normal retention strategies are sufficient."
            elif prob < decision_threshold:
                risk_class = "Medium Risk"
                risk_color = "medium-risk"
                risk_description = f"The customer shows signs of dissatisfaction but is below the target threshold of {decision_threshold * 100:.1f}%. Monitor activity."
            else:
                risk_class = "High Risk"
                risk_color = "high-risk"
                risk_description = f"The customer is at significant risk of churning (above targeting threshold of {decision_threshold * 100:.1f}%). Retention outreach is financially optimized."
                
            st.markdown(f"""
            <div class="metric-container {risk_color}">
                <h3>Risk Level: {risk_class}</h3>
                <h1>{prob * 100:.1f}% Churn Probability</h1>
                <p style="margin-top: 1rem;">{risk_description}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Economic reasoning details
            st.markdown("### Churn Economics Summary")
            expected_cost_do_nothing = prob * clv
            expected_cost_target = retention_cost + prob * (1.0 - acceptance_rate) * clv
            net_benefit = expected_cost_do_nothing - expected_cost_target
            
            if pred == 1:
                st.markdown(f"""
                <div class="economics-container">
                    <div class="economics-header recommendation-send">
                        Recommendation: Send Retention Offer
                    </div>
                    <div class="economics-grid">
                        <div class="economics-card cost-do-nothing">
                            <div class="econ-label">Cost (Do Nothing)</div>
                            <div class="econ-value">${expected_cost_do_nothing:.2f}</div>
                        </div>
                        <div class="economics-card cost-target">
                            <div class="econ-label">Cost (Targeted)</div>
                            <div class="econ-value">${expected_cost_target:.2f}</div>
                        </div>
                        <div class="economics-card net-benefit positive">
                            <div class="econ-label">Net Benefit</div>
                            <div class="econ-value">+${net_benefit:.2f}</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="economics-container">
                    <div class="economics-header recommendation-skip">
                        Recommendation: Do Not Send Offer
                    </div>
                    <div class="economics-grid">
                        <div class="economics-card cost-do-nothing">
                            <div class="econ-label">Cost (Do Nothing)</div>
                            <div class="econ-value">${expected_cost_do_nothing:.2f}</div>
                        </div>
                        <div class="economics-card cost-target">
                            <div class="econ-label">Cost (Targeted)</div>
                            <div class="econ-value">${expected_cost_target:.2f}</div>
                        </div>
                        <div class="economics-card net-benefit negative">
                            <div class="econ-label">Net Benefit</div>
                            <div class="econ-value">-${abs(net_benefit):.2f}</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
        with res_col2:
            if sample_df is not None:
                st.subheader("Feature Explanations", anchor=False)
                with st.spinner("Calculating SHAP values..."):
                    try:
                        fig = generate_shap_plot(pipeline, input_data, sample_df)
                        import io
                        buf = io.BytesIO()
                        fig.savefig(buf, format="svg", bbox_inches="tight", transparent=False)
                        buf.seek(0)
                        svg_string = buf.getvalue().decode("utf-8")
                        st.markdown(f'<div class="svg-container">{svg_string}</div>', unsafe_allow_html=True)
                        plt.close(fig)
                        st.caption("Red bars indicate features that INCREASE the probability of churn. Blue bars indicate features that DECREASE the probability.")
                    except Exception as e:
                        st.error(f"Could not render SHAP plot: {e}")

with tab2:
    st.subheader("Batch Customer Predictions", anchor=False)
    st.write("Upload a CSV file containing multiple customer records (matching the Kaggle Telco Customer Churn format) to obtain predictions in batch.")
    
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.write(f"Loaded {batch_df.shape[0]} records.")
        st.dataframe(batch_df.head())
        
        if st.button("Run Batch Inference"):
            with st.spinner("Processing batch predictions..."):
                try:
                    # Make predictions
                    pred_probs = pipeline.predict_proba(batch_df)[:, 1]
                    pred_classes_default = (pred_probs >= 0.50).astype(int)
                    pred_classes_opt = (pred_probs >= decision_threshold).astype(int)
                    
                    # Create results dataframe
                    output_df = batch_df.copy()
                    output_df['Churn_Probability'] = pred_probs
                    output_df['Churn_Prediction_Standard'] = ['Yes' if p == 1 else 'No' for p in pred_classes_default]
                    output_df['Churn_Prediction_Optimized'] = ['Yes' if p == 1 else 'No' for p in pred_classes_opt]
                    
                    st.success("Batch inference completed successfully!")
                    
                    # Determine if actual churn labels are present
                    has_actual_labels = False
                    y_actual = None
                    if 'Churn' in batch_df.columns:
                        has_actual_labels = True
                        y_actual = batch_df['Churn'].map({'Yes': 1, 'No': 0, 1: 1, 0: 0}).fillna(0).values
                    
                    # Compute campaign economics
                    n_records = len(batch_df)
                    
                    # Do Nothing Costs
                    if has_actual_labels:
                        cost_none = np.sum(y_actual) * clv
                    else:
                        cost_none = np.sum(pred_probs) * clv
                        
                    # Standard (0.50) Strategy Costs
                    target_std = pred_classes_default
                    if has_actual_labels:
                        cost_std = np.sum(target_std * (retention_cost + y_actual * (1.0 - acceptance_rate) * clv) + (1.0 - target_std) * (y_actual * clv))
                    else:
                        cost_std = np.sum(target_std * (retention_cost + pred_probs * (1.0 - acceptance_rate) * clv) + (1.0 - target_std) * (pred_probs * clv))
                        
                    # Optimized Strategy Costs
                    target_opt = pred_classes_opt
                    if has_actual_labels:
                        cost_opt = np.sum(target_opt * (retention_cost + y_actual * (1.0 - acceptance_rate) * clv) + (1.0 - target_opt) * (y_actual * clv))
                    else:
                        cost_opt = np.sum(target_opt * (retention_cost + pred_probs * (1.0 - acceptance_rate) * clv) + (1.0 - target_opt) * (pred_probs * clv))
                    
                    # Savings and ROI calculations
                    savings_vs_none = cost_none - cost_opt
                    savings_vs_std = cost_std - cost_opt
                    
                    n_targeted = np.sum(target_opt)
                    total_campaign_spend = n_targeted * retention_cost
                    
                    # ROI calculation
                    if total_campaign_spend > 0:
                        # Benefits are either actual saves or expected saves
                        if has_actual_labels:
                            # Expected saves = probability of saving actual churners targeted
                            saves = np.sum(target_opt * y_actual * acceptance_rate)
                        else:
                            saves = np.sum(target_opt * pred_probs * acceptance_rate)
                        total_saved_revenue = saves * clv
                        roi = ((total_saved_revenue - total_campaign_spend) / total_campaign_spend) * 100.0
                    else:
                        total_saved_revenue = 0.0
                        roi = 0.0
                    
                    # Display Business Economics Metrics Dashboard
                    st.markdown("---")
                    st.subheader("Batch Business Economics Dashboard", anchor=False)
                    
                    mode_text = "Actual (Ground Truth Labels)" if has_actual_labels else "Expected (Model Probabilities)"
                    st.caption(f"Financial estimates based on: **{mode_text}**")
                    
                    metric_col1, metric_col2, metric_col3 = st.columns(3)
                    with metric_col1:
                        st.metric("Total Campaign Spend", f"${total_campaign_spend:,.2f}", help="Total cost of offering incentives to targeted customers.")
                    with metric_col2:
                        st.metric("Net Savings vs. Do Nothing", f"${savings_vs_none:,.2f}", delta=None)
                    with metric_col3:
                        st.metric("Net Savings vs. Standard (0.5)", f"${savings_vs_std:,.2f}", delta=f"${savings_vs_std:,.2f}" if savings_vs_std > 0 else None)
                        
                    res_col1, res_col2 = st.columns([1.2, 1.0])
                    
                    with res_col1:
                        # Summary table
                        metrics_table = pd.DataFrame({
                            'Strategy Metric': [
                                'Targeted Customers', 
                                'Retention Campaign Spend', 
                                'Expected Customer Saves', 
                                'Retained Value / Saved Revenue', 
                                'Total Cost (Campaign + Losses)', 
                                'Campaign ROI (%)'
                            ],
                            'Do Nothing': [0, "$0.00", 0.0, "$0.00", f"${cost_none:,.2f}", "0.0%"],
                            'Standard (0.50)': [
                                np.sum(target_std), 
                                f"${np.sum(target_std) * retention_cost:,.2f}",
                                f"{np.sum(target_std * y_actual * acceptance_rate if has_actual_labels else target_std * pred_probs * acceptance_rate):.1f}",
                                f"${np.sum(target_std * y_actual * acceptance_rate if has_actual_labels else target_std * pred_probs * acceptance_rate) * clv:,.2f}",
                                f"${cost_std:,.2f}",
                                f"{((np.sum(target_std * y_actual * acceptance_rate if has_actual_labels else target_std * pred_probs * acceptance_rate) * clv - np.sum(target_std) * retention_cost) / (np.sum(target_std) * retention_cost) * 100.0 if np.sum(target_std) > 0 else 0.0):.1f}%"
                            ],
                            'Optimized (p*)': [
                                n_targeted, 
                                f"${total_campaign_spend:,.2f}",
                                f"{saves:.1f}",
                                f"${total_saved_revenue:,.2f}",
                                f"${cost_opt:,.2f}",
                                f"{roi:.1f}%"
                            ]
                        })
                        st.subheader("Strategy Comparison", anchor=False)
                        st.dataframe(metrics_table, use_container_width=True)
                        
                    with res_col2:
                        fig = generate_cost_comparison_chart(cost_none, cost_std, cost_opt, decision_threshold)
                        import io
                        buf = io.BytesIO()
                        fig.savefig(buf, format="svg", bbox_inches="tight", transparent=False)
                        buf.seek(0)
                        svg_string = buf.getvalue().decode("utf-8")
                        st.markdown(f'<div class="svg-container">{svg_string}</div>', unsafe_allow_html=True)
                        plt.close(fig)
                    
                    st.markdown("---")
                    st.subheader("Predictions Preview", anchor=False)
                    # Show preview of predictions
                    preview_cols = ['customerID', 'Churn_Probability', 'Churn_Prediction_Standard', 'Churn_Prediction_Optimized']
                    available_preview_cols = [c for c in preview_cols if c in output_df.columns]
                    if not available_preview_cols:
                        available_preview_cols = ['Churn_Probability', 'Churn_Prediction_Standard', 'Churn_Prediction_Optimized']
                    st.dataframe(output_df[available_preview_cols].head())
                    
                    # Download button for predicted results
                    csv_data = output_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="Download Full Batch Predictions CSV",
                        data=csv_data,
                        file_name="telco_churn_predictions.csv",
                        mime="text/csv"
                    )
                except Exception as e:
                    st.error(f"An error occurred during batch prediction: {e}")

# Inject Javascript for Scroll-Reveal Fade-in animations
st.markdown("""
<script>
    const doc = window.parent !== window ? window.parent.document : document;
    
    function applyScrollAnimations() {
        const observer = new IntersectionObserver((entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    entry.target.classList.add('visible');
                } else {
                    entry.target.classList.remove('visible');
                }
            });
        }, { threshold: 0.05 });

        // Select major dashboard sections to animate
        const selectors = '.metric-container, [data-testid="stBlock"], .stPlot, [data-testid="stExpander"]';
        doc.querySelectorAll(selectors).forEach(el => {
            if (!el.classList.contains('scroll-reveal')) {
                el.classList.add('scroll-reveal');
                observer.observe(el);
            }
        });
    }

    // Run periodically to bind animations to newly rendered Streamlit components
    if (!window.scrollObserverInterval) {
        window.scrollObserverInterval = setInterval(applyScrollAnimations, 800);
    }
    applyScrollAnimations();
</script>
""", unsafe_allow_html=True)
