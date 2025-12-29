# climate_trend_app.py

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

# -------------------------------
# Page Configuration
st.set_page_config(
    page_title="Climate Trend Prediction",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------
# Load Dataset
@st.cache_data
def load_data():
    df = pd.read_csv("data/GLB.Ts+dSST.csv", skiprows=1)
    df.replace({"***": np.nan, "": np.nan}, inplace=True)
    df = df[["Year", "J-D"]].dropna()
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["J-D"] = pd.to_numeric(df["J-D"], errors="coerce")
    df = df.dropna()
    df["anomaly_C"] = df["J-D"] / 100.0
    return df

# Load trained model and scaler
@st.cache_resource
def load_models():
    model = joblib.load("models/best_climate_model.pkl")
    scaler = joblib.load("models/scaler2.pkl")
    return model, scaler

df = load_data()
model, scaler = load_models()

# -------------------------------
# Header Section with Gradient Background
st.markdown("""
<div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
            padding: 40px; 
            border-radius: 15px; 
            margin-bottom: 30px;'>
    <h1 style='color: white; margin: 0; font-size: 2.5em;'>Climate Trend Prediction Dashboard 🌡️</h1>
    <p style='color: white; margin-top: 10px; font-size: 1.1em; opacity: 0.95;'>
        AI-powered early detection tool for global temperature trend evaluation
    </p>
</div>
""", unsafe_allow_html=True)

# Collapsible Overview Section
with st.expander("📊 Overview", expanded=False):
    st.markdown("""
    ### What This App Predicts
    
    **Temperature Anomaly** is the difference between the observed temperature and the long-term average (baseline period: 1951-1980).
    
    - **Positive values (+)** → Warmer than historical average
    - **Negative values (−)** → Cooler than historical average
    - **Example:** +1.5°C means the year was 1.5°C warmer than the 1951-1980 average
    """)

# -------------------------------
# Sidebar - Controls & Filters
st.sidebar.header("🎛️ Prediction Controls")
st.sidebar.markdown("---")

# Year range filter for historical data
st.sidebar.subheader("📅 Historical Data Filter")
year_range = st.sidebar.slider(
    "Select year range to display:",
    min_value=int(df["Year"].min()),
    max_value=int(df["Year"].max()),
    value=(1980, int(df["Year"].max())),
    step=1
)

# Prediction settings
st.sidebar.subheader("🔮 Prediction Settings")
year_input = st.sidebar.number_input(
    "Target year for prediction:",
    min_value=1880,
    max_value=2100,
    value=2030,
    step=1,
    help="Enter any year between 1880-2100 to get temperature anomaly prediction"
)

forecast_years = st.sidebar.slider(
    "Short-term forecast horizon:",
    min_value=1,
    max_value=10,
    value=5,
    help="Number of years ahead to forecast"
)

show_uncertainty = st.sidebar.checkbox("Show uncertainty bands", value=False)

# -------------------------------
# Main Content - 3 Column Layout
col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    st.metric(
        label="📈 Current Anomaly",
        value=f"{df['anomaly_C'].iloc[-1]:.2f}°C",
        delta=f"{df['anomaly_C'].iloc[-1] - df['anomaly_C'].iloc[-2]:.2f}°C vs prev year"
    )

with col2:
    st.metric(
        label="📊 Data Points Available",
        value=f"{len(df):,}",
        delta=f"{df['Year'].iloc[-1] - df['Year'].iloc[0]} years"
    )

with col3:
    avg_recent = df[df["Year"] >= 2010]["anomaly_C"].mean()
    st.metric(
        label="🌡️ Recent Decade Average",
        value=f"{avg_recent:.2f}°C",
        delta="(2010-present)"
    )

st.markdown("---")

# -------------------------------
# Tab Layout for Better Organization
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Historical Trend",
    "🔮 Future Predictions",
    "📊 Data Explorer",
    "💡 Understanding Results"
])

# -------------------------------
# TAB 1: Historical Trend
with tab1:
    st.subheader("Global Temperature Anomaly Trend (1880–Present)")
    
    # Filter data based on sidebar selection
    df_filtered = df[(df["Year"] >= year_range[0]) & (df["Year"] <= year_range[1])]
    
    # Generate trend line
    X_all = df_filtered["Year"].values.reshape(-1, 1)
    X_all_scaled = scaler.transform(X_all)
    trend_line = model.predict(X_all_scaled)
    
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    ax1.scatter(df_filtered["Year"], df_filtered["anomaly_C"], 
                color="steelblue", alpha=0.6, s=30, label="Observed Data")
    ax1.plot(df_filtered["Year"], trend_line, 
             color="red", linewidth=2.5, label="Predicted Trend")
    ax1.axhline(y=0, color='gray', linestyle='--', linewidth=1, alpha=0.5, label="Baseline (0°C)")
    ax1.fill_between(df_filtered["Year"], 0, df_filtered["anomaly_C"], 
                      where=(df_filtered["anomaly_C"] > 0), alpha=0.2, color='red', label="Warming")
    ax1.fill_between(df_filtered["Year"], 0, df_filtered["anomaly_C"], 
                      where=(df_filtered["anomaly_C"] <= 0), alpha=0.2, color='blue', label="Cooling")
    
    ax1.set_xlabel("Year", fontsize=12, fontweight='bold')
    ax1.set_ylabel("Temperature Anomaly (°C)", fontsize=12, fontweight='bold')
    ax1.set_title(f"Temperature Anomaly: {year_range[0]}–{year_range[1]}", 
                  fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    st.pyplot(fig1)
    
    # Statistics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Warmest Year", 
                  f"{int(df_filtered.loc[df_filtered['anomaly_C'].idxmax(), 'Year'])}", 
                  f"{df_filtered['anomaly_C'].max():.2f}°C")
    with col2:
        st.metric("Coolest Year", 
                  f"{int(df_filtered.loc[df_filtered['anomaly_C'].idxmin(), 'Year'])}", 
                  f"{df_filtered['anomaly_C'].min():.2f}°C")
    with col3:
        st.metric("Average Anomaly", f"{df_filtered['anomaly_C'].mean():.2f}°C")
    with col4:
        st.metric("Temperature Range", f"{df_filtered['anomaly_C'].max() - df_filtered['anomaly_C'].min():.2f}°C")

# -------------------------------
# TAB 2: Future Predictions
with tab2:
    st.subheader(f"🔮 Temperature Predictions Starting from {year_input}")
    
    # Single year prediction with emphasis
    X_new = np.array([[year_input]])
    X_new_scaled = scaler.transform(X_new)
    predicted_anomaly = model.predict(X_new_scaled)[0]
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown(f"""
        <div style='background-color: #1f77b4; padding: 30px; border-radius: 15px; text-align: center;'>
            <h2 style='color: white; margin: 0;'>{year_input}</h2>
            <h1 style='color: white; margin: 10px 0;'>{predicted_anomaly:.2f}°C</h1>
            <p style='color: white; margin: 0;'>Predicted Temperature Anomaly</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Interpretation
        if predicted_anomaly > 1.5:
            status = "🔥 Significantly Warmer"
            color = "#ff4444"
        elif predicted_anomaly > 0.5:
            status = "🌡️ Moderately Warmer"
            color = "#ff9944"
        elif predicted_anomaly > 0:
            status = "☀️ Slightly Warmer"
            color = "#ffcc44"
        else:
            status = "❄️ Below Average"
            color = "#4444ff"
        
        st.markdown(f"""
        <div style='background-color: {color}; padding: 15px; border-radius: 10px; text-align: center;'>
            <h3 style='color: white; margin: 0;'>{status}</h3>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        # Short-term forecast
        st.markdown(f"**{forecast_years}-Year Forecast ({year_input}–{year_input + forecast_years})**")
        
        forecast_range = np.arange(year_input, year_input + forecast_years + 1).reshape(-1, 1)
        forecast_scaled = scaler.transform(forecast_range)
        forecast_preds = model.predict(forecast_scaled)
        
        forecast_df = pd.DataFrame({
            "Year": forecast_range.flatten(),
            "Predicted Anomaly (°C)": forecast_preds,
            "vs 1951-1980 Baseline": ["+" + f"{x:.2f}°C" if x >= 0 else f"{x:.2f}°C" for x in forecast_preds]
        })
        
        st.dataframe(
            forecast_df.style.background_gradient(subset=['Predicted Anomaly (°C)'], cmap='RdYlBu_r'),
            use_container_width=True,
            height=250
        )
    
    # Visualization
    st.markdown("---")
    st.markdown(f"**📊 {forecast_years}-Year Projection Visualization**")
    
    fig2, ax2 = plt.subplots(figsize=(12, 5))
    ax2.plot(forecast_range.flatten(), forecast_preds, '-o', 
             color='darkorange', linewidth=2.5, markersize=8, label='Predicted Anomaly')
    ax2.fill_between(forecast_range.flatten(), 0, forecast_preds, alpha=0.3, color='orange')
    ax2.axhline(y=0, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='Baseline')
    
    if show_uncertainty:
        # Add simple uncertainty bands (±0.1°C as example)
        ax2.fill_between(forecast_range.flatten(), 
                         forecast_preds - 0.1, forecast_preds + 0.1, 
                         alpha=0.2, color='gray', label='Uncertainty Range')
    
    ax2.set_xlabel("Year", fontsize=12, fontweight='bold')
    ax2.set_ylabel("Predicted Anomaly (°C)", fontsize=12, fontweight='bold')
    ax2.set_title(f"Temperature Forecast: {year_input}–{year_input + forecast_years}", 
                  fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    st.pyplot(fig2)

# -------------------------------
# TAB 3: Data Explorer
with tab3:
    st.subheader("📊 Interactive Data Explorer")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("**Full Historical Dataset**")
        st.dataframe(
            df[["Year", "anomaly_C"]].rename(columns={"anomaly_C": "Temperature Anomaly (°C)"}),
            use_container_width=True,
            height=400
        )
    
    with col2:
        st.markdown("**Statistical Summary**")
        summary_stats = df["anomaly_C"].describe()
        summary_df = pd.DataFrame({
            "Statistic": ["Count", "Mean", "Std Dev", "Min", "25%", "Median", "75%", "Max"],
            "Value (°C)": [
                f"{summary_stats['count']:.0f}",
                f"{summary_stats['mean']:.3f}",
                f"{summary_stats['std']:.3f}",
                f"{summary_stats['min']:.3f}",
                f"{summary_stats['25%']:.3f}",
                f"{summary_stats['50%']:.3f}",
                f"{summary_stats['75%']:.3f}",
                f"{summary_stats['max']:.3f}"
            ]
        })
        st.dataframe(summary_df, use_container_width=True, hide_index=True)
        
        st.markdown("---")
        st.markdown("**Decade Averages**")
        df_decades = df.copy()
        df_decades["Decade"] = (df_decades["Year"] // 10) * 10
        decade_avg = df_decades.groupby("Decade")["anomaly_C"].mean().reset_index()
        decade_avg.columns = ["Decade", "Avg Anomaly (°C)"]
        st.dataframe(decade_avg, use_container_width=True, hide_index=True)

# -------------------------------
# TAB 4: Understanding Results
with tab4:
    st.subheader("💡 How to Interpret These Predictions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 📖 Key Concepts
        
        **What is Temperature Anomaly?**
        - Difference from the 1951-1980 average temperature
        - **Baseline (0°C)** = Average temperature during 1951-1980
        - **Positive (+)** = Warmer than baseline
        - **Negative (−)** = Cooler than baseline
        
        **Example:**
        - If 2025 shows +1.5°C, it means temperatures were 1.5°C warmer than the 1951-1980 average
        
        ---
        
        ### 🎯 Model Performance
        
        This prediction model uses:
        - **Machine Learning Algorithm:** Linear Regression
        - **Training Data:** 140+ years of global temperature records
        - **Input:** Year
        - **Output:** Temperature anomaly prediction
        
        **Accuracy Notes:**
        - Long-term trends: High confidence
        - Short-term (1-5 years): Moderate confidence
        - Individual years: Lower confidence (natural variability)
        """)
    
    with col2:
        st.markdown("""
        ### 🌍 Climate Pattern Factors
        
        **Why temperatures fluctuate:**
        
        🌊 **El Niño / La Niña Cycles**
        - Natural ocean-atmosphere patterns
        - Cause year-to-year variations
        - El Niño → warming; La Niña → cooling
        
        🌋 **Volcanic Eruptions**
        - Large eruptions can cool the planet temporarily
        - Effects last 1-3 years
        
        ☀️ **Solar Activity**
        - 11-year solar cycles
        - Minor influence on temperature
        
        🏭 **Human Activity**
        - Greenhouse gas emissions
        - Primary driver of long-term warming trend
        
        ---
        
        ### ⚠️ Important Limitations
        
        - **Not a weather forecast** (predicts climate trends, not daily weather)
        - **Uncertainty increases** with longer time horizons
        - **Natural variability** can cause deviations from predictions
        - **Model assumes** continuation of current trends
        """)
    
    st.markdown("---")
    st.info("""
    **💡 Tip:** Use the sidebar controls to explore different time periods and forecast horizons. 
    The model performs best for understanding long-term trends rather than precise year-to-year predictions.
    """)

# -------------------------------
# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 20px;'>
    <p>Data Source: GISS Surface Temperature Analysis (GISTEMP) | Model: Scikit-learn Linear Regression</p>
    <p>For research and educational purposes only</p>
</div>
""", unsafe_allow_html=True)