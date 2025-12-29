import streamlit as st
import numpy as np
import joblib

# Page Configuration
st.set_page_config(
    page_title="Stroke Risk Assessment",
    page_icon="🧠",
    layout="wide"
)

# Load external CSS
def load_css(file_name):
    with open(file_name) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

# Try to load external CSS, fallback to inline if file doesn't exist
try:
    load_css('assets/style.css')
except:
    # Inline CSS as fallback
    st.markdown("""
        <style>
        .main {
            background-color: #f8f9fa;
        }
        .stButton>button {
            width: 100%;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            color: white;
            font-weight: 600;
            padding: 12px;
            border-radius: 8px;
            border: none;
            font-size: 16px;
            transition: all 0.3s;
        }
        .stButton>button:hover {
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3);
        }
        .header-compact {
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
        }
        div[data-testid="stRadio"] > label {
            font-size: 14px;
            font-weight: 500;
        }
        .element-container {
            background: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        }
        </style>
    """, unsafe_allow_html=True)

# Compact Header
st.markdown("""
    <div class='header-compact'>
        <h2 style='margin: 0;'>Stroke Risk Assessment Dashboard</h2>
        <p style='margin: 5px 0 0 0; opacity: 0.9; font-size: 14px;'>AI-powered early detection tool for stroke risk evaluation</p>
    </div>
""", unsafe_allow_html=True)

# Overview Section
with st.expander("📖 Overview", expanded=False):
    st.markdown("""
    **What is this tool?**
    
    This assessment uses machine learning to evaluate stroke risk based on your current symptoms. 
    It analyzes 15 different symptoms related to cardiovascular health and physical conditions.
    
    **How to use:**
    1. Answer each symptom question (Yes/No)
    2. Click "Analyze Risk" button
    3. Review your personalized results
    
    **Important:** This tool is for informational purposes only and does not replace professional medical advice. 
    Always consult healthcare professionals for medical concerns.
    """)

# Load Model
@st.cache_resource
def load_model_and_scaler():
    model = joblib.load("models/stroke_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    return model, scaler

try:
    model, scaler = load_model_and_scaler()
except Exception as e:
    st.error(f"Error: {e}")
    st.stop()

# Main Layout - 3 columns
col_left, col_center, col_right = st.columns([1, 1, 1])

with col_left:
    with st.container(border=True):
        st.markdown("### Heart & Circulation")
        
        Chest_Pain = st.radio("Chest pain", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True)
        Irregular_Heartbeat = st.radio("Irregular heartbeat", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True)
        Shortness_of_Breath = st.radio("Difficulty breathing", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True)
        High_BP = st.radio("High blood pressure", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True)
        Chest_Discomfort = st.radio("Chest discomfort (activity)", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True)
        Swelling = st.radio("Swelling (legs/feet)", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True)
        Cold_Hands = st.radio("Cold hands/feet", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True)
        Persistent_Cough = st.radio("Persistent cough", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True)

with col_center:
    with st.container(border=True):
        st.markdown("### Physical Symptoms")
        
        Pain_Areas = st.radio("Pain (neck/jaw/shoulder/back)", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True)
        Fatigue = st.radio("Fatigue or weakness", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True)
        Dizziness = st.radio("Dizziness", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True)
        Sweating = st.radio("Excessive sweating", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True)
        Nausea = st.radio("Nausea/vomiting", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True)
        Sleep_Apnea = st.radio("Sleep apnea/snoring", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True)
        Anxiety = st.radio("Anxiety/dread", [0, 1], format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True)

with col_right:
    with st.container(border=True):
        st.markdown("### Summary")
        
        features = np.array([[Chest_Pain, Shortness_of_Breath, Irregular_Heartbeat, Fatigue,
                              Dizziness, Swelling, Pain_Areas, Sweating, Persistent_Cough,
                              Nausea, High_BP, Chest_Discomfort, Cold_Hands,
                              Sleep_Apnea, Anxiety]])
        
        symptoms_count = np.sum(features)
        
        st.metric("Symptoms Selected", f"{symptoms_count}/15")
    
    # Action Button
    analyze_btn = st.button("🔍 Analyze Risk", use_container_width=True)
    
    # Results Section (appears after button click)
    if analyze_btn:
        features_scaled = scaler.transform(features)
        
        with st.spinner("Analyzing..."):
            import time
            time.sleep(0.5)
            
            pred = model.predict(features_scaled)[0]
            prob = model.predict_proba(features_scaled)[0][1]
        
        # Results Card
        with st.container(border=True):
            st.markdown("### Results")
            
            risk_text = "ELEVATED RISK" if pred == 1 else "LOW RISK"
            risk_color = "#ff6b6b" if pred == 1 else "#51cf66"
            
            st.markdown(f"""
                <div style='text-align: center; padding: 20px; background: {risk_color}; 
                     border-radius: 10px; color: white;'>
                    <h2 style='margin: 0;'>{risk_text}</h2>
                    <h1 style='font-size: 48px; margin: 10px 0;'>{prob:.0%}</h1>
                    <p style='margin: 0;'>Risk Probability</p>
                </div>
            """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Metrics
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Probability", f"{prob:.1%}")
            with col_b:
                severity = "Critical" if prob >= 0.80 else "High" if prob >= 0.60 else "Moderate" if prob >= 0.40 else "Low"
                st.metric("Severity", severity)
        
        # Recommendation Card
        with st.container(border=True):
            st.markdown("### Recommendation")
            
            if prob >= 0.80:
                st.error("**Urgent:** Seek immediate medical attention.")
            elif prob >= 0.60:
                st.warning("**Important:** Consult a doctor within 24-48 hours.")
            elif prob >= 0.40:
                st.info("**Advised:** Schedule a check-up soon.")
            else:
                st.success("**Maintain:** Continue healthy habits.")

# Footer
st.markdown("---")
st.caption("⚠️ For informational purposes only. Not a substitute for professional medical advice.")
