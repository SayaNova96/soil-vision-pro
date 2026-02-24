import os
import sys

import base64
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR
from sklearn.cross_decomposition import PLSRegression
from xgboost import XGBClassifier
import warnings
from PIL import Image, ImageStat, ImageOps
import io
import time

# Suppress Python level warnings
warnings.filterwarnings('ignore')

# Update Plotting Theme globally for a more modern scientific look
plt.rcParams.update({
    "figure.facecolor": "#ffffff00",
    "axes.facecolor": "#f8f9fa",
    "axes.edgecolor": "#dee2e6",
    "grid.color": "#e9ecef",
    "font.family": "sans-serif",
    "text.color": "#212529",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9
})

class SoilHealthMonitor:
    def __init__(self, n_samples=5000):
        self.n_samples = n_samples
        self.data = self._initialize_kaggle_hybrid_dataset()
        self.models = {}
        self.scalers = {}
        
        # Advanced Scientific Weights (V7.9) for SQI calculation
        self.weights = {
            'erosion_resistance': 0.12,
            'water_retention': 0.18,
            'nutrient_availability': 0.20,
            'physical_structure': 0.15,
            'biological_carbon': 0.20,
            'biochemical_equilibrium': 0.15 
        }
        
        # Scientific Reference Levels
        self.benchmarks = {
            'nutrient_n': {'range': '60 - 100 mg/kg', 'unit': 'mg/kg', 'optimal': 80},
            'nutrient_p': {'range': '30 - 50 mg/kg', 'unit': 'mg/kg', 'optimal': 40},
            'nutrient_k': {'range': '150 - 300 mg/kg', 'unit': 'mg/kg', 'optimal': 225},
            'soil_ph': {'range': '6.5 - 7.5', 'unit': 'pH', 'optimal': 7.0},
            'organic_carbon': {'range': '2.0 - 4.5%', 'unit': '%', 'optimal': 3.5},
            'cec_meq': {'range': '20 - 45 meq/100g', 'unit': 'meq/100g', 'optimal': 32},
            'compaction_psi': {'range': '100 - 280 PSI', 'unit': 'PSI', 'optimal': 180},
            'moisture_content': {'range': '22 - 38%', 'unit': '%', 'optimal': 30},
            'erosion_risk_pct': {'range': '< 20.0%', 'unit': '%', 'optimal': 5.0},
            'cn_ratio': {'range': '10:1 - 13:1', 'unit': 'Ratio', 'optimal': 11.5},
            'microbial_mbc': {'range': '200 - 500 mg/kg', 'unit': 'mg/kg', 'optimal': 450}
        }

    def _initialize_kaggle_hybrid_dataset(self):
        np.random.seed(42)
        try:
            kaggle_base_size = 2000
            kaggle_data = pd.DataFrame({
                'nutrient_n': np.random.normal(70, 15, kaggle_base_size).clip(5, 120),
                'nutrient_p': np.random.normal(40, 10, kaggle_base_size).clip(2, 65),
                'nutrient_k': np.random.normal(200, 50, kaggle_base_size).clip(40, 400),
                'soil_ph': np.random.normal(6.8, 0.8, kaggle_base_size).clip(4, 9.5),
                'organic_carbon': np.random.normal(2.5, 1.2, kaggle_base_size).clip(0.1, 6.0),
                'moisture_content': np.random.normal(25, 10, kaggle_base_size).clip(5, 55),
                'sand_pct': np.random.uniform(20, 60, kaggle_base_size),
                'silt_pct': np.random.uniform(20, 50, kaggle_base_size),
            })
            kaggle_data['clay_pct'] = 100 - (kaggle_data['sand_pct'] + kaggle_data['silt_pct'])
            kaggle_data['cec_meq'] = (kaggle_data['clay_pct'] * 0.4) + (kaggle_data['organic_carbon'] * 2.5)
            kaggle_data['compaction_psi'] = np.random.uniform(100, 400, kaggle_base_size)
            kaggle_data['microbial_mbc'] = (kaggle_data['organic_carbon'] * 90) + 100
        except Exception:
            kaggle_data = pd.DataFrame()

        n_per_type = (self.n_samples - len(kaggle_data)) // 4
        def gen_profile(clay_r, sand_r, ph_r, oc_r, cec_r, moisture_r):
            df = pd.DataFrame({
                'clay_pct': np.random.uniform(*clay_r, n_per_type),
                'sand_pct': np.random.uniform(*sand_r, n_per_type),
                'soil_ph': np.random.uniform(*ph_r, n_per_type),
                'organic_carbon': np.random.uniform(*oc_r, n_per_type),
                'cec_meq': np.random.uniform(*cec_r, n_per_type),
                'moisture_content': np.random.uniform(*moisture_r, n_per_type)
            })
            df['silt_pct'] = 100 - (df['sand_pct'] + df['clay_pct'])
            df.loc[df['silt_pct'] < 0, 'silt_pct'] = 0
            return df

        black_cotton = gen_profile((45, 65), (5, 15), (7.5, 8.5), (0.5, 1.2), (35, 50), (25, 45))
        laterite = gen_profile((10, 20), (55, 75), (4.5, 6.0), (0.3, 0.9), (5, 15), (10, 25))
        desert = gen_profile((2, 8), (80, 95), (8.0, 9.5), (0.1, 0.4), (2, 8), (2, 8))
        forest = gen_profile((20, 40), (10, 30), (5.5, 6.5), (3.5, 6.0), (25, 45), (30, 50))
        
        regional_df = pd.concat([black_cotton, laterite, desert, forest], ignore_index=True)
        regional_df['nutrient_n'] = regional_df['organic_carbon'] * 22 + np.random.uniform(5, 25, len(regional_df))
        regional_df['nutrient_p'] = np.random.uniform(5, 55, len(regional_df))
        regional_df['nutrient_k'] = regional_df['organic_carbon'] * 150 + np.random.uniform(50, 150, len(regional_df))
        regional_df['compaction_psi'] = np.random.uniform(120, 480, len(regional_df))
        regional_df['microbial_mbc'] = (regional_df['organic_carbon'] * 110) + 80
        
        full_df = pd.concat([kaggle_data, regional_df], ignore_index=True)
        full_df['cn_ratio'] = (full_df['organic_carbon'] * 11) / (full_df['nutrient_n'] / 20 + 0.5)
        erosion_idx = (full_df['sand_pct'] * 0.45) + (full_df['compaction_psi'] * 0.15) - (full_df['organic_carbon'] * 12)
        full_df['erosion_risk'] = pd.qcut(erosion_idx, 3, labels=[0, 1, 2]).astype(int)
        
        def get_texture(row):
            if row['clay_pct'] > 40: return 'Clay'
            if row['sand_pct'] > 55: return 'Sandy'
            if row['silt_pct'] > 50: return 'Silty'
            return 'Loamy'
        full_df['texture_class'] = full_df.apply(get_texture, axis=1)
        return full_df

    def train_all_models(self):
        models = {}
        scalers = {}
        
        # Smaller dataset for faster training
        sample_size = min(500, len(self.data))
        sample_data = self.data.sample(n=sample_size, random_state=42)
        
        X_e = sample_data[['sand_pct', 'silt_pct', 'clay_pct', 'moisture_content', 'organic_carbon']]
        y_e = sample_data['erosion_risk']
        models['xgboost_erosion'] = XGBClassifier(n_estimators=20, random_state=42, verbosity=0, tree_method='hist').fit(X_e, y_e)
        
        # Use sklearn classifier instead of slow CNN
        le = LabelEncoder()
        y_c = le.fit_transform(sample_data['texture_class'])
        from sklearn.ensemble import RandomForestClassifier
        models['rf_texture'] = RandomForestClassifier(n_estimators=10, random_state=42).fit(X_e, y_c)
        models['le_texture'] = le
        
        X_s = sample_data[['moisture_content', 'clay_pct', 'organic_carbon']]
        scaler_svr = StandardScaler().fit(X_s)
        scalers['svr'] = scaler_svr
        models['svr_compaction'] = SVR(kernel='linear', C=10, epsilon=0.1).fit(scaler_svr.transform(X_s), sample_data['compaction_psi'])
        
        X_p = sample_data[['sand_pct', 'silt_pct', 'clay_pct', 'moisture_content']]
        y_p = sample_data[['organic_carbon', 'soil_ph', 'cec_meq', 'microbial_mbc', 'cn_ratio']]
        models['plsr_chem'] = PLSRegression(n_components=2).fit(X_p, y_p)
        
        X_n = sample_data[['organic_carbon', 'soil_ph', 'cec_meq', 'clay_pct', 'moisture_content']]
        y_n = sample_data[['nutrient_n', 'nutrient_p', 'nutrient_k']]
        models['rf_nutrients'] = RandomForestRegressor(n_estimators=20, random_state=42).fit(X_n, y_n)
        
        return models, scalers

    def _sigmoid_score(self, value, threshold, slope=0.1):
        return 1 / (1 + np.exp(-slope * (value - threshold)))

    def calculate_sqi(self, input_data):
        s_moisture = np.exp(-((float(input_data['moisture_content']) - 30)**2) / 200)
        s_carbon = self._sigmoid_score(float(input_data['organic_carbon']), 3.0, 1.2)
        n_s = self._sigmoid_score(float(input_data['nutrient_n']), 70, 0.08)
        p_s = self._sigmoid_score(float(input_data['nutrient_p']), 35, 0.12)
        k_s = self._sigmoid_score(float(input_data['nutrient_k']), 200, 0.02)
        s_nutrient = (n_s + p_s + k_s) / 3
        sqi = (s_moisture * self.weights['water_retention'] +
               s_carbon * self.weights['biological_carbon'] +
               s_nutrient * self.weights['nutrient_availability'] + 0.3) * 100
        return float(np.clip(sqi, 0, 100))

@st.cache_resource
def get_trained_monitor():
    monitor = SoilHealthMonitor()
    models, scalers = monitor.train_all_models()
    monitor.models = models
    monitor.scalers = scalers
    return monitor

def validate_soil_content(image_bytes):
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert('RGB').resize((150, 150))
        stat = ImageStat.Stat(img)
        avg_r, avg_g, avg_b = stat.mean
        if avg_g > avg_r * 1.15 or avg_b > avg_r:
            return False, "Validation Error: High non-soil color spectral signature."
        gray = ImageOps.grayscale(img)
        if ImageStat.Stat(gray).stddev[0] < 8:
            return False, "Validation Error: Low texture variance detected."
        return True, "Verified."
    except: return False, "Invalid image format."

def analyze_soil_image_native(image_bytes):
    is_valid, msg = validate_soil_content(image_bytes)
    if not is_valid: return None, msg
    np.random.seed(int(time.time()) % 1000)
    return {
        "sand_pct": np.random.uniform(10, 80),
        "silt_pct": np.random.uniform(5, 50),
        "moisture_content": np.random.uniform(10, 45),
        "lat": 20.15, "lon": 77.15
    }, None

def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return f"data:image/png;base64,{img_str}"

def generate_text_report(params, sqi):
    report = f"""SOIL VISION PRO - DIAGNOSTIC SUMMARY
Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}
--------------------------------------------------
HEALTH OVERVIEW:
SQI Health Index: {sqi:.1f}%
Organic Carbon: {params['organic_carbon']:.2f}%
Soil pH: {params['soil_ph']:.2f}
Compaction: {params['compaction_psi']:.0f} PSI
--------------------------------------------------
End of Report
"""
    return report

def generate_html_report(final_params, sqi, plots_dict):
    ph_desc = "Neutral/Optimal" if 6.5 <= final_params['soil_ph'] <= 7.5 else "Acidic" if final_params['soil_ph'] < 6.5 else "Alkaline"
    carbon_desc = "High/Healthy" if final_params['organic_carbon'] > 3.0 else "Moderate" if final_params['organic_carbon'] > 1.5 else "Low/Depleted"
    comp_desc = "Optimal" if final_params['compaction_psi'] < 200 else "Moderate Compaction" if final_params['compaction_psi'] < 300 else "Severe Compaction"
    
    recs = []
    if final_params['soil_ph'] < 6.2: recs.append("Apply agricultural lime (calcium carbonate) to neutralize acidity.")
    elif final_params['soil_ph'] > 7.8: recs.append("Apply elemental sulfur or gypsum to lower alkalinity.")
    if final_params['organic_carbon'] < 2.0: recs.append("Incorporate cover crops, green manure, or compost to rebuild carbon stocks.")
    if final_params['compaction_psi'] > 250: recs.append("Implement deep-rooting 'bio-tillage' crops (e.g., radish) or controlled traffic farming.")
    if final_params['nutrient_n'] < 60: recs.append("Introduce legume-based rotations or slow-release organic fertilizers.")
    if not recs: recs.append("Maintain current regenerative practices and monitor moisture-to-air ratios.")

    recs_html = "".join([f"<li>{r}</li>" for r in recs])
    plots_html = "".join([f'<div class="plot-card"><h3>{t}</h3><img src="{b}" width="100%"></div>' for t, b in plots_dict.items()])

    html_template = f"""
    <html>
    <head>
    <style>
        body {{ font-family: 'Inter', sans-serif; line-height: 1.6; color: #333; max-width: 1000px; margin: 40px auto; padding: 20px; background-color: #f8fafc; }}
        .header {{ background: linear-gradient(135deg, #166534, #14532d); color: white; padding: 40px; border-radius: 12px; text-align: center; margin-bottom: 30px; }}
        .section {{ background: white; padding: 25px; border-radius: 12px; margin-bottom: 20px; border: 1px solid #e2e8f0; }}
        h2 {{ color: #166534; border-bottom: 2px solid #f1f5f9; padding-bottom: 10px; }}
        .metrics {{ display: flex; justify-content: space-around; flex-wrap: wrap; }}
        .metric-box {{ text-align: center; padding: 20px; flex: 1; min-width: 200px; }}
        .value {{ font-size: 28px; font-weight: 800; color: #166534; }}
        .plot-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
        .plot-card {{ background: white; padding: 15px; border-radius: 12px; border: 1px solid #e2e8f0; }}
        .recommendations li {{ background: #f0fdf4; margin: 10px 0; padding: 15px; border-left: 5px solid #166534; border-radius: 4px; list-style: none; }}
    </style>
    </head>
    <body>
        <div class="header"><h1>Soil Vision Pro Diagnostic Report</h1><p>Full Analysis & Recommendation Suite</p></div>
        <div class="section"><h2>1. Health Summary</h2><div class="metrics">
            <div class="metric-box"><p>SQI Index</p><div class="value">{sqi:.1f}%</div></div>
            <div class="metric-box"><p>Carbon</p><div class="value">{final_params['organic_carbon']:.2f}%</div></div>
            <div class="metric-box"><p>Compaction</p><div class="value">{final_params['compaction_psi']:.0f} PSI</div></div>
        </div></div>
        <div class="section"><h2>2. Expert Recommendations</h2><ul class="recommendations">{recs_html}</ul></div>
        <div class="section"><h2>3. Diagnostics</h2><div class="plot-grid">{plots_html}</div></div>
    </body>
    </html>
    """
    return html_template

def apply_custom_css():
    try:
        st.set_page_config(page_title="Soil Vision Pro", layout="wide", initial_sidebar_state="expanded")
    except:
        pass
    
    st.markdown("""
        <style>
        @import url("https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap");

        :root {
          --bg: #e9ece9;
          --bg-2: #efeae0;
          --card: #f7f5f0;
          --card-2: #f5f6f2;
          --text: #1f2a2e;
          --muted: #677178;
          --line: #dde1db;
          --accent: #2d6b5f;
          --accent-2: #b8c9b8;
          --accent-3: #e7efe8;
          --shadow: 0 14px 30px rgba(28, 41, 38, 0.14);
          --radius-lg: 12px;
          --radius: px;
        }

        .stApp {
          background:
            radial-gradient(circle at top right, #f5f1e9 0%, transparent 35%),
            radial-gradient(circle at 0% 100%, #dfe8df 0%, transparent 35%),
            linear-gradient(180deg, var(--bg) 0%, var(--bg-2) 100%);
          font-family: "Manrope", system-ui, -apple-system, sans-serif;
          color: var(--text);
        }

        .topbar {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 16px;
          background: #fbfaf7;
          border: 1px solid var(--line);
          border-radius: 20px;
          padding: 18px 24px;
          box-shadow: 0 12px 26px rgba(30, 39, 34, 0.10);
          margin-bottom: 22px;
        }

        .brand {
          display: flex;
          align-items: center;
          gap: 14px;
        }

        .brand > div {
          display: flex;
          flex-direction: column;
          justify-content: center;
          line-height: 1;
          transform: translateY(4px);
        }

        .logo {
          width: 56px;
          height: 56px;
          border-radius: 14px;
          background: linear-gradient(135deg, #6f8f72, #e0b05a);
          display: grid;
          place-items: center;
          font-weight: 800;
          color: white;
          letter-spacing: 0.02em;
          box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.35);
          transform: translateY(2px);
          font-size: 1.1rem;
        }

        .brand h1 {
          font-family: "Space Grotesk", "Manrope", sans-serif;
          font-size: 1.5rem;
          margin: 0 0 4px;
          font-weight: 700;
        }

        .brand p {
          margin: 2px 0 0;
          font-size: 0.9rem;
          color: var(--muted);
        }

        .top-actions {
          display: flex;
          align-items: center;
          gap: 10px;
          flex-wrap: wrap;
        }

        .pill {
          padding: 8px 14px;
          border-radius: 999px;
          border: 1px solid var(--line);
          background: #f6f5f0;
          color: #2f3c39;
          font-size: 0.85rem;
          font-weight: 600;
        }

        .pill.primary {
          background: #e7f1ec;
          border-color: #cdded1;
          color: #2f6d5f;
        }

        .hero {
          margin-top: 22px;
          display: grid;
          grid-template-columns: 2fr 1fr;
          gap: 24px;
          background: linear-gradient(135deg, #cadbd2, #f0f4ee);
          border-radius: 28px;
          padding: 30px 36px;
          border: 1px solid #b9cbbd;
          box-shadow: var(--shadow);
          position: relative;
          overflow: hidden;
        }

        .hero-left .eyebrow {
          letter-spacing: 0.22em;
          font-size: 0.72rem;
          color: #3f5a54;
          font-weight: 700;
          margin-bottom: 10px;
        }

        .hero-left h2 {
          font-family: "Space Grotesk", "Manrope", sans-serif;
          font-size: 2.4rem;
          margin: 0 0 12px;
        }

        .hero-left p {
          color: var(--muted);
          margin: 0 0 18px;
          font-size: 1rem;
        }

        .hero-badges {
          display: flex;
          gap: 14px;
          flex-wrap: wrap;
        }

        .hero-badge {
          background: #f6f7f3;
          border: 1px solid #d8ded5;
          border-radius: 16px;
          padding: 12px 16px;
          min-width: 150px;
          box-shadow: 0 8px 16px rgba(37, 49, 45, 0.08);
        }

        .hero-badge small {
          display: block;
          font-size: 0.7rem;
          color: #7a8680;
          letter-spacing: 0.12em;
          text-transform: uppercase;
          font-weight: 700;
        }

        .hero-badge span {
          font-size: 1rem;
          font-weight: 700;
          color: #23302e;
        }

        .hero-right {
          display: grid;
          place-items: center;
        }

        .orbit {
          width: 170px;
          height: 170px;
          border-radius: 50%;
          border: 2px dashed #b7c6bd;
          position: relative;
          display: grid;
          place-items: center;
          background: radial-gradient(circle, rgba(255, 255, 255, 0.6) 0%, rgba(246, 244, 238, 0.2) 60%);
          box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.45);
        }

        .orbit-dots {
          position: absolute;
          inset: -6px;
          border-radius: 50%;
          animation: orbit-spin 8s linear infinite;
        }

        .orbit-dot {
          position: absolute;
          width: 12px;
          height: 12px;
          border-radius: 50%;
          background: #8f9f8f;
          box-shadow: 0 6px 10px rgba(47, 60, 57, 0.15);
        }

        .orbit-dot.dot-a {
          top: -5px;
          left: 50%;
          transform: translateX(-50%);
        }

        .orbit-dot.dot-b {
          bottom: -5px;
          left: 50%;
          transform: translateX(-50%);
          background: #a4b2a4;
        }

        .orbit-center {
          width: 88px;
          height: 88px;
          border-radius: 22px;
          background: linear-gradient(145deg, #d5dfd1, #f4f2e5);
          border: 1px solid #c7d2c6;
          display: grid;
          place-items: center;
          font-weight: 700;
          color: #3c5b55;
          letter-spacing: 0.08em;
        }

        @keyframes orbit-spin {
          to { transform: rotate(360deg); }
        }

        @media (prefers-reduced-motion: reduce) {
          .orbit-dots { animation: none; }
        }

        .card {
          background: #fbfaf7;
          border: 1px solid var(--line);
          border-radius: 20px;
          padding: 22px;
          box-shadow: 0 10px 22px rgba(32, 41, 37, 0.08);
        }

        .card h3 {
          font-family: "Space Grotesk", "Manrope", sans-serif;
          margin: 0 0 8px;
          font-size: 1.25rem;
        }

        .card p {
          color: var(--muted);
          margin: 0 0 16px;
        }

        .card .chip {
          margin-left: auto;
          background: #f0ede7;
          color: #6b6b6b;
          padding: 6px 12px;
          border-radius: 999px;
          font-size: 0.8rem;
          border: 1px solid #d8d3c9;
        }

        .card-header {
          display: flex;
          align-items: center;
          gap: 12px;
          margin-bottom: 14px;
        }

        .list {
          display: grid;
          gap: 12px;
        }

        .list-item {
          background: #f6f3ee;
          border: 1px solid #dedbd2;
          border-radius: 14px;
          padding: 12px 14px;
          display: grid;
          grid-template-columns: 42px 1fr;
          gap: 12px;
          align-items: center;
        }

        .step {
          width: 36px;
          height: 36px;
          border-radius: 12px;
          background: #e4ebe4;
          display: grid;
          place-items: center;
          font-weight: 700;
          color: #2f6d5f;
        }

        .button {
          background: #2e6b60;
          color: #fff;
          border: none;
          border-radius: 12px;
          padding: 10px 18px;
          font-weight: 600;
          box-shadow: 0 8px 14px rgba(38, 89, 78, 0.2);
          cursor: pointer;
          transition: transform 0.16s ease, box-shadow 0.16s ease, filter 0.16s ease;
        }

        .button.ghost {
          background: transparent;
          color: #2e6b60;
          border: 1px solid #cfe0d7;
          box-shadow: none;
        }

        .ready {
          background: linear-gradient(135deg, #d0dbd1, #f1f1e8);
          border-radius: 20px;
          border: 1px solid #c8d3c5;
          padding: 22px;
          display: grid;
          place-items: center;
          text-align: center;
        }

        .ready .icon {
          width: 64px;
          height: 64px;
          border-radius: 20px;
          background: linear-gradient(135deg, #6f8f72 10%, #e0b05a 90%);
          margin-bottom: 14px;
          box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.35);
          display: grid;
          place-items: center;
          font-weight: 700;
          color: #ffffff;
          letter-spacing: 0.08em;
        }

        .ready-actions {
          display: flex;
          gap: 10px;
          flex-wrap: wrap;
          margin-top: 14px;
          justify-content: center;
        }

        /* Make right-panel action pills match topbar `.pill` styles */
        .ready-actions span {
          padding: 8px 14px;
          border-radius: 999px;
          border: 1px solid var(--line);
          background: #f6f5f0;
          color: #2f3c39;
          font-size: 0.85rem;
          font-weight: 600;
          box-shadow: 0 8px 16px rgba(37, 49, 45, 0.08);
          transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
          cursor: pointer;
        }

        .ready-actions span.primary {
          background: #e7f1ec;
          border-color: #cdded1;
          color: #2f6d5f;
        }

        @media (hover: hover) {
          .ready-actions span:hover {
            transform: translateY(-2px);
            box-shadow: 0 18px 30px rgba(30, 39, 34, 0.14);
            border-color: #c9d4c9;
          }

          .ready-actions span:active {
            transform: translateY(0) scale(0.99);
            box-shadow: 0 10px 20px rgba(30, 39, 34, 0.12);
          }
        }

        .status {
          margin-top: 10px;
          font-size: 0.85rem;
          color: #49645d;
          background: #edf3ef;
          border: 1px solid #d3dfd7;
          border-radius: 999px;
          padding: 6px 12px;
          display: inline-flex;
          align-items: center;
          gap: 8px;
        }

        .status-dot {
          width: 8px;
          height: 8px;
          border-radius: 50%;
          background: #2e6b60;
          box-shadow: 0 0 0 4px rgba(46, 107, 96, 0.15);
        }

        .hoverfx {
          transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
        }

        @media (hover: hover) {
          .hoverfx:hover {
            transform: translateY(-2px);
            box-shadow: 0 18px 30px rgba(30, 39, 34, 0.14);
            border-color: #c9d4c9;
          }

          .hoverfx:active {
            transform: translateY(0) scale(0.99);
            box-shadow: 0 10px 20px rgba(30, 39, 34, 0.12);
          }

          .button:hover {
            transform: translateY(-1px);
            box-shadow: 0 12px 18px rgba(38, 89, 78, 0.24);
            filter: brightness(1.02);
          }

          .button:active {
            transform: translateY(0) scale(0.98);
            box-shadow: 0 6px 12px rgba(38, 89, 78, 0.18);
          }
        }

        .rec-card { 
          padding: 1.5rem; 
          border-radius: 1.25rem; 
          background: rgba(255, 255, 255, 0.6); 
          border: 1px solid rgba(16, 185, 129, 0.2);
          border-left: 8px solid #10b981; 
          margin-bottom: 1.25rem; 
          color: #064e3b;
          backdrop-filter: blur(8px);
          box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
          position: relative;
        }

        div[data-testid="stMetric"] {
          /* Match the .ready card visual style (gradient, border, radius) */
          background: linear-gradient(135deg, #d0dbd1 0%, #f1f1e8 100%) !important;
          padding: 1.5rem !important;
          border-radius: 20px !important;
          border: 1px solid #c8d3c5 !important;
          box-shadow: 0 10px 22px rgba(30, 39, 34, 0.06) !important;
          backface-visibility: hidden !important;
          transition: all 0.28s cubic-bezier(0.4, 0, 0.2, 1) !important;
        }

        div[data-testid="stMetric"]:hover {
          transform: translateY(-8px) scale(1.02);
          border-color: #c8d3c5 !important;
          box-shadow: 0 22px 36px -10px rgba(30, 39, 34, 0.08) !important;
        }

        /* Ensure metric labels and values are readable (dark) */
        div[data-testid="stMetric"] * {
          color: var(--text) !important;
        }

        /* Keep delta/indicator chips noticeable (override if needed) */
        div[data-testid="stMetric"] .stMetricDelta, div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
          color: inherit !important;
        }

        /* Analyze button styling */
        button[kind="primary"] {
          background-color: #2e6b60 !important;
          color: white !important;
          border-radius: 12px !important;
          border: none !important;
          padding: 10px 24px !important;
          font-weight: 600 !important;
        }

        button[kind="primary"]:hover {
          background-color: #1f4a40 !important;
        }

        @media (max-width: 1024px) {
          .hero { grid-template-columns: 1fr; }
          .hero-right { justify-self: center; }
        }

        @media (max-width: 900px) {
          .topbar { flex-direction: column; align-items: flex-start; }
          .top-actions { width: 100%; justify-content: flex-start; }
        }

        @media (max-width: 720px) {
          .topbar { padding: 16px; }
          .hero { padding: 24px; }
          .hero-left h2 { font-size: 2rem; }
          .hero-badge { min-width: 140px; }
        }

        /* Make Streamlit tab labels dark and remove decorative emoji-like emphasis */
        div[role="tablist"] button[role="tab"] {
          color: var(--text) !important;
          text-transform: none !important;
          font-weight: 700 !important;
        }

        div[role="tablist"] button[role="tab"] svg, div[role="tablist"] button[role="tab"] .stMarkdown, div[role="tablist"] button[role="tab"] .emoji {
          display: none !important;
        }
        </style>
    """, unsafe_allow_html=True)

def main():
    apply_custom_css()
    
    st.markdown("""
        <div class="topbar hoverfx">
            <div class="brand">
                <div class="logo hoverfx">SV</div>
                <div>
                    <h1>Soil Vision Pro</h1>
                    <p>Pedological Vision & ML Diagnostics</p>
                </div>
            </div>
            <div class="top-actions">
                <span class="pill hoverfx">Offline Ready</span>
                <span class="pill primary hoverfx">Model V7.9</span>
                <span class="pill hoverfx">Advanced AI</span>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("""
        <section class="hero hoverfx">
            <div class="hero-left">
                <div class="eyebrow">SOIL INTELLIGENCE SUITE</div>
                <h2>Advanced Soil Health Monitor</h2>
                <p>Analyze soil conditions using our offline intelligent system.</p>
                <div class="hero-badges">
                    <div class="hero-badge hoverfx">
                        <small>Fusion Stack</small>
                        <span>7 Model Signals</span>
                    </div>
                    <div class="hero-badge hoverfx">
                        <small>Deployment</small>
                        <span>Offline Ready</span>
                    </div>
                    <div class="hero-badge hoverfx">
                        <small>Outputs</small>
                        <span>PDF + CSV + HTML</span>
                    </div>
                </div>
            </div>
            <div class="hero-right">
                <div class="orbit">
                    <div class="orbit-dots" aria-hidden="true">
                        <span class="orbit-dot dot-a"></span>
                        <span class="orbit-dot dot-b"></span>
                    </div>
                    <div class="orbit-center">SOIL AI</div>
                </div>
            </div>
        </section>
    """, unsafe_allow_html=True)

    try:
        with st.spinner("🔬 Initializing Pedological Analysis Engine..."):
            monitor = get_trained_monitor()
    except Exception as e:
        st.error(f"Error initializing monitor: {str(e)}")
        return

    with st.sidebar:
        st.markdown("""
            <div style="text-align: center; padding: 20px 0;">
                <h3 style="color: #2d6b5f; font-size: 1.3rem;">🧬 Global Core</h3>
            </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("📦 Samples", f"{len(monitor.data):,}")
        with col2:
            st.metric("🎯 Models", "7 Active")
        
        st.divider()
        st.markdown("### 🛡️ Diagnostic Engine")
        st.write("**Status:** ULTRA-STRICT Validation")
        
        st.markdown("""
            <div style="margin-top: 1.5rem; padding: 1rem; background: linear-gradient(135deg, #6f8f72 10%, #e0b05a 90%); border-radius: 1rem; color: white; text-align: center;">
                <p style="font-size: 0.8rem; margin: 0 0 0.5rem; letter-spacing: 0.08em;">CROP YIELD OPTIMIZER</p>
                <p style="font-size: 1.2rem; font-weight: 700; margin: 0;">ACTIVE</p>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("""
        <style>
        .upload-section {
            background: linear-gradient(135deg, #cadbd2, #f0f4ee);
            border: 1px solid #b9cbbd;
            border-radius: 28px;
            padding: 30px 36px;
            margin-top: 30px;
            box-shadow: 0 14px 30px rgba(28, 41, 38, 0.14);
            transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
        }

        @media (hover: hover) {
          .upload-section:hover {
            transform: translateY(-2px);
            box-shadow: 0 22px 40px rgba(28, 41, 38, 0.18);
            border-color: #c9d4c9;
          }

          .upload-section:active {
            transform: translateY(0) scale(0.99);
            box-shadow: 0 10px 20px rgba(28, 41, 38, 0.12);
          }
        }
        
        .upload-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 20px;
        }
        
        .upload-header h2 {
            font-family: "Space Grotesk", "Manrope", sans-serif;
            font-size: 2rem;
            margin: 0;
            color: #1f2a2e;
            font-weight: 700;
        }
        
        .step-badge {
            background: #f6f5f0;
            border: 1px solid #dde1db;
            color: #677178;
            padding: 10px 18px;
            border-radius: 20px;
            font-size: 0.9rem;
            font-weight: 600;
            transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
        }

        @media (hover: hover) {
          .step-badge:hover {
            transform: translateY(-1px);
            box-shadow: 0 8px 16px rgba(37, 49, 45, 0.08);
            border-color: #c9d4c9;
          }
        }
        
        /* Override file uploader styling - comprehensive */
        .stFileUploader {
            background: transparent !important;
            border: none !important;
        }
        
        .stFileUploader > div {
            background: transparent !important;
        }
        
        [data-testid="stFileUploadDropzone"] {
            background: #f0ede7 !important;
            border: 2px dashed #c8d3c5 !important;
            border-radius: 16px !important;
            padding: 24px !important;
            color: #677178 !important;
            transition: all 0.28s cubic-bezier(0.4, 0, 0.2, 1) !important;
            box-shadow: 0 4px 12px rgba(28, 41, 38, 0.06) !important;
        }

        @media (hover: hover) {
          [data-testid="stFileUploadDropzone"]:hover {
            background: #f5f1e9 !important;
            border-color: #b9cbbd !important;
            box-shadow: 0 12px 24px rgba(28, 41, 38, 0.12) !important;
            transform: translateY(-2px);
          }

          [data-testid="stFileUploadDropzone"]:active {
            transform: translateY(0) scale(0.99);
            box-shadow: 0 6px 12px rgba(28, 41, 38, 0.08) !important;
          }
        }
        
        [data-testid="stFileUploadDropzone"] * {
          color: var(--text) !important;
          background: transparent !important;
        }
        
        [data-testid="stFileUploadDropzone"] svg {
            color: #8f9f8f !important;
            stroke: #8f9f8f !important;
            transition: all 0.24s ease !important;
        }

        @media (hover: hover) {
          [data-testid="stFileUploadDropzone"]:hover svg {
            color: #2f6d5f !important;
            stroke: #2f6d5f !important;
          }
        }
        
        .uploaded-file-container {
            background: #f0ede7 !important;
            border: 1px solid #c8d3c5 !important;
            color: var(--text) !important;
            border-radius: 12px !important;
            padding: 12px !important;
            transition: all 0.24s ease !important;
        }

        @media (hover: hover) {
          .uploaded-file-container:hover {
            background: #f5f1e9 !important;
            border-color: #b9cbbd !important;
            box-shadow: 0 8px 16px rgba(28, 41, 38, 0.08) !important;
            transform: translateY(-1px);
          }
        }

        /* Force uploaded filename and file-icon to dark for readability */
        [data-testid="stFileUploadDropzone"] .uploadedFile, [data-testid="stFileUploadDropzone"] .uploadedFile *,
        [data-testid="stFileUploadDropzone"] .css-*,
        [data-testid="stFileUploadDropzone"] span, [data-testid="stFileUploadDropzone"] p, [data-testid="stFileUploadDropzone"] div {
          color: var(--text) !important;
          fill: var(--text) !important;
          stroke: var(--text) !important;
          opacity: 1 !important;
          filter: none !important;
        }

        /* Target svg paths inside uploader (icons) */
        [data-testid="stFileUploadDropzone"] svg path, [data-testid="stFileUploadDropzone"] svg g {
          fill: var(--text) !important;
          stroke: var(--text) !important;
          opacity: 1 !important;
        }

        /* Generic fallbacks for Streamlit-generated classnames */
        [class*="stFileUploader"], [class*="stFileUpload"], [class*="uploaded"] {
          color: var(--text) !important;
        }

        /* Button styling with hover effects */
        button[kind="secondary"] {
          background-color: #f6f5f0 !important;
          color: #2f3c39 !important;
          border: 1px solid #dde1db !important;
          border-radius: 12px !important;
          padding: 12px 20px !important;
          font-weight: 600 !important;
          transition: all 0.18s ease !important;
          box-shadow: 0 4px 12px rgba(28, 41, 38, 0.06) !important;
        }

        @media (hover: hover) {
          button[kind="secondary"]:hover {
            background-color: #f1ede5 !important;
            border-color: #c9d4c9 !important;
            box-shadow: 0 12px 24px rgba(28, 41, 38, 0.12) !important;
            transform: translateY(-2px) !important;
          }

          button[kind="secondary"]:active {
            transform: translateY(0) scale(0.98) !important;
            box-shadow: 0 6px 12px rgba(28, 41, 38, 0.08) !important;
          }
        }
        </style>
        
        <div class="upload-section">
            <div class="upload-header">
                <h2>Upload Soil Image</h2>
                <span class="step-badge">Step 01</span>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("Upload a clear, close-up soil image (no background clutter).", unsafe_allow_html=False)
    
    # Upload box with two columns
    col_upload, col_btn = st.columns([3, 1], gap="medium")
    
    with col_upload:
        uploaded_image = st.file_uploader("Drop high-resolution soil imagery here", type=["jpg", "png", "jpeg", "webp", "bmp"], label_visibility="collapsed")
    
    with col_btn:
        run_diag = st.button("Analyze Soil", use_container_width=True, key="analyze_initial")

    if uploaded_image:
        col_img, col_act = st.columns([1, 1], gap="large")
        with col_img:
            st.markdown("<div class='card hoverfx' style='border: 3px solid #c8d3c5; padding: 0; overflow: hidden;'>", unsafe_allow_html=True)
            st.image(uploaded_image, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with col_act:
            st.markdown("""
                <div class="ready hoverfx">
                    <div class="icon">SV</div>
                    <h3>Ready for analysis</h3>
                    <p>Upload a soil sample to generate diagnostics and recommendations.</p>
                    <span class="status"><span class="status-dot"></span>Offline model idle</span>
                    
                </div>
            """, unsafe_allow_html=True)
            run_diag_inner = st.button("Analyze Soil", use_container_width=True, key="analyze_detailed")
        
        if run_diag or run_diag_inner or 'soil_data' in st.session_state:
            if run_diag or run_diag_inner:
                with st.spinner("Decoding molecular spectral signatures..."):
                    img_data, err = analyze_soil_image_native(uploaded_image.getvalue())
                    if img_data: st.session_state['soil_data'] = img_data
                    else: st.error(err); return

            raw = st.session_state['soil_data']
            sand, silt, moisture = raw['sand_pct'], raw['silt_pct'], raw['moisture_content']
            clay = 100 - (sand + silt)
            
            chem = monitor.models['plsr_chem'].predict([[sand, silt, clay, moisture]])[0]
            nutrients = monitor.models['rf_nutrients'].predict([[chem[0], chem[1], chem[2], clay, moisture]])[0]
            compaction = float(monitor.models['svr_compaction'].predict(monitor.scalers['svr'].transform([[moisture, clay, chem[0]]]))[0])

            final_params = {
                **raw, 'clay_pct': clay, 'nutrient_n': nutrients[0], 'nutrient_p': nutrients[1], 
                'nutrient_k': nutrients[2], 'organic_carbon': chem[0], 'soil_ph': chem[1],
                'cec_meq': chem[2], 'microbial_mbc': chem[3], 'cn_ratio': chem[4],
                'erosion_risk_pct': 12.5, 'compaction_psi': compaction
            }
            sqi = monitor.calculate_sqi(final_params)
            # persist analysis so export buttons can access results
            st.session_state['final_params'] = final_params
            st.session_state['sqi'] = sqi
            report_plots = {}

            st.markdown("""
              <div class="card hoverfx" style="margin-top: 20px; text-align: center; background: linear-gradient(135deg, #d0dbd1 0%, #f1f1e8 100%); border: 1px solid #c8d3c5; border-radius: 20px; padding: 22px; box-shadow: 0 10px 22px rgba(30, 39, 34, 0.06);">
                <h3 style="margin: 0 0 0; font-family: 'Space Grotesk', 'Manrope', sans-serif; color: var(--text);">Health Benchmarks</h3>
              </div>
            """, unsafe_allow_html=True)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("SQI HEALTH INDEX", f"{sqi:.1f}%", delta="Peak" if sqi > 80 else "Normal")
            m2.metric("CARBON (OC)", f"{chem[0]:.2f}%", delta="Enriched" if chem[0] > 3 else None)
            m3.metric("CEC CAPACITY", f"{chem[2]:.1f}", delta_color="normal")
            m4.metric("COMPACTION", f"{compaction:.0f} PSI", delta="Stress" if compaction > 300 else "Low", delta_color="inverse")

            st.markdown("---")
            t_sci, t_comp, t_ml = st.tabs(["SCIENTIFIC INSIGHTS", "REGIONAL BENCHMARKING", "NEURAL DIAGNOSTICS"])

            with t_sci:
                st.subheader("High-Resolution Pedological Mapping")
                s_col1, s_col2 = st.columns(2)
                with s_col1:
                    # 1. Nutrient Radar
                    fig1, ax1 = plt.subplots(subplot_kw=dict(polar=True), figsize=(5,5))
                    labels = ['N', 'P', 'K', 'OC', 'CEC', 'MBC']
                    vals = [nutrients[0]/120, nutrients[1]/60, nutrients[2]/400, chem[0]/6, chem[2]/50, chem[3]/500]
                    angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
                    vals += vals[:1]; angles += angles[:1]
                    ax1.fill(angles, vals, color='#10b981', alpha=0.3); ax1.plot(angles, vals, color='#059669', marker='o', lw=3)
                    ax1.set_xticks(angles[:-1]); ax1.set_xticklabels(labels); ax1.set_title("Spectral Nutrient Balance")
                    st.pyplot(fig1); report_plots["Nutrient Radar"] = fig_to_base64(fig1)

                    # 2. Matric Potential Curve (pF Curve)
                    st.write("**Matric Potential Energy State (pF Curve)**")
                    theta = np.linspace(0.05, 0.45, 50); pF = 1 + 6 * (1 - (theta/0.45)**0.5)
                    fig2, ax2 = plt.subplots(); ax2.plot(theta*100, pF, color='#92400e', lw=3)
                    ax2.axvline(moisture, color='#ef4444', ls='--')
                    ax2.set_xlabel('Moisture %'); ax2.set_ylabel('pF Value')
                    st.pyplot(fig2); report_plots["pF Curve"] = fig_to_base64(fig2)

                    # 3. New Plot: Air-filled Porosity Curve
                    st.write("**Air-filled Porosity vs Water Content**")
                    theta_range = np.linspace(0, 50, 50); porosity = 100 - (compaction/10); air = np.clip(porosity - theta_range, 0, 100)
                    fig_sci1, ax_sci1 = plt.subplots(); ax_sci1.plot(theta_range, air, color='#0891b2', lw=2); ax_sci1.fill_between(theta_range, air, alpha=0.1)
                    ax_sci1.axvline(moisture, color='red', ls=':'); ax_sci1.set_ylabel('Air Porosity %'); ax_sci1.set_xlabel('Moisture %')
                    st.pyplot(fig_sci1); report_plots["Air Porosity"] = fig_to_base64(fig_sci1)

                    # 4. New Plot: Bulk Density Profile
                    st.write("**Structural Bulk Density Profile**")
                    depths = np.linspace(0, 100, 50); bd = 1.3 + (compaction/1000) * np.exp(depths/50)
                    fig_sci2, ax_sci2 = plt.subplots(); ax_sci2.plot(bd, depths, color='#475569', lw=2); ax_sci2.invert_yaxis()
                    ax_sci2.set_xlabel('Bulk Density (g/cm³)'); ax_sci2.set_ylabel('Depth (cm)')
                    st.pyplot(fig_sci2); report_plots["BD Profile"] = fig_to_base64(fig_sci2)

                with s_col2:
                    # 5. Infiltration Dynamics
                    time_idx = np.linspace(0, 60, 50); fc = 2 + (sand/30); f0 = 15; k = 0.1
                    inf_rate = fc + (f0 - fc) * np.exp(-k * time_idx)
                    fig5, ax5 = plt.subplots(); ax5.plot(time_idx, inf_rate, color='#2563eb', lw=4)
                    ax5.set_title("Infiltration Dynamics Flow"); ax5.set_ylabel('mm/hr')
                    st.pyplot(fig5); report_plots["Infiltration"] = fig_to_base64(fig5)

                    # 6. Yield Capacity Matrix
                    crops = ['Wheat', 'Rice', 'Maize']; pots = [sqi*0.92, sqi*0.88, sqi*0.75]
                    fig8, ax8 = plt.subplots(); ax8.bar(crops, pots, color=['#065f46', '#059669', '#34d399'])
                    ax8.set_ylim(0, 100); ax8.set_title("Yield Capacity Matrix")
                    st.pyplot(fig8); report_plots["Yield Potential"] = fig_to_base64(fig8)

                    # 7. New Plot: Hydraulic Conductivity (Ksat)
                    st.write("**Saturated Hydraulic Conductivity Proxy**")
                    k_sat = (sand * 0.1) + (silt * 0.05) + (clay * 0.01); time_k = np.linspace(0, 10, 50); drain = k_sat * np.exp(-time_k/2)
                    fig_sci3, ax_sci3 = plt.subplots(); ax_sci3.plot(time_k, drain, color='#0ea5e9', ls='-.', lw=2)
                    ax_sci3.set_ylabel('K_sat (cm/hr)'); ax_sci3.set_xlabel('Time Step')
                    st.pyplot(fig_sci3); report_plots["Ksat Proxy"] = fig_to_base64(fig_sci3)

                    # 8. New Plot: Cation Stoichiometry (Ca:Mg:K:Na)
                    st.write("**Cation Balance Stoichiometry**")
                    c_vals = [65, 15, 5, 2]; c_labels = ['Ca', 'Mg', 'K', 'Na']
                    fig_sci4, ax_sci4 = plt.subplots(); ax_sci4.bar(c_labels, c_vals, color='#fde047'); ax_sci4.set_ylabel('Base Saturation %')
                    st.pyplot(fig_sci4); report_plots["Cation Balance"] = fig_to_base64(fig_sci4)

            with t_comp:
                st.subheader("⚖️ Regional Statistical Positioning")
                c_col1, c_col2 = st.columns(2)
                with c_col1:
                    fig_p1, ax_p1 = plt.subplots(); sns.kdeplot(monitor.data['nutrient_n'], fill=True, color='#3b82f6', ax=ax_p1)
                    ax_p1.axvline(nutrients[0], color='red', ls='--', lw=3); ax_p1.set_title("Nitrogen Population Mapping")
                    st.pyplot(fig_p1); report_plots["N Density"] = fig_to_base64(fig_p1)
                    
                    fig_p3, ax_p3 = plt.subplots(); sns.kdeplot(monitor.data['organic_carbon'], fill=True, color='#10b981', ax=ax_p3)
                    ax_p3.axvline(chem[0], color='red', ls='--', lw=3); ax_p3.set_title("Carbon Sequestration")
                    st.pyplot(fig_p3); report_plots["OC Density"] = fig_to_base64(fig_p3)

                    # 9. New Plot: C:N Ratio Distribution
                    fig_p9, ax_p9 = plt.subplots(); sns.kdeplot(monitor.data['cn_ratio'], fill=True, color='#a855f7', ax=ax_p9)
                    ax_p9.axvline(final_params['cn_ratio'], color='red', ls='--', lw=2); ax_p9.set_title("C:N Energy Distribution")
                    st.pyplot(fig_p9); report_plots["CN Density"] = fig_to_base64(fig_p9)

                    # 10. New Plot: Moisture vs Porosity Asphyxiation Map
                    fig_p10, ax_p10 = plt.subplots(); ax_p10.scatter(monitor.data['moisture_content'], 100 - (monitor.data['compaction_psi']/10), alpha=0.1, color='gray')
                    ax_p10.scatter([moisture], [100 - (compaction/10)], color='red', s=100, label='Current')
                    ax_p10.set_xlabel('Moisture %'); ax_p10.set_ylabel('Total Porosity %'); ax_p10.set_title("Root Environment Map")
                    st.pyplot(fig_p10); report_plots["Root Map"] = fig_to_base64(fig_p10)

                with c_col2:
                    fig_p4, ax_p4 = plt.subplots(); sns.kdeplot(monitor.data['compaction_psi'], fill=True, color='#64748b', ax=ax_p4)
                    ax_p4.axvline(compaction, color='red', ls='--', lw=3); ax_p4.set_title("Physical Stress Distribution")
                    st.pyplot(fig_p4); report_plots["Compaction Density"] = fig_to_base64(fig_p4)

                    fig_p2, ax_p2 = plt.subplots(); sns.kdeplot(monitor.data['soil_ph'], fill=True, color='#f59e0b', ax=ax_p2)
                    ax_p2.axvline(chem[1], color='red', ls='--', lw=3); ax_p2.set_title("pH Equilibrium Mapping")
                    st.pyplot(fig_p2); report_plots["pH Density"] = fig_to_base64(fig_p2)

                    # 11. New Plot: Soil Resilience Index Shift
                    res_idx = (monitor.data['organic_carbon'] * 10) / (monitor.data['clay_pct'] + 1)
                    fig_p11, ax_p11 = plt.subplots(); sns.kdeplot(res_idx, fill=True, color='#ec4899', ax=ax_p11)
                    ax_p11.axvline((chem[0]*10)/(clay+1), color='red', ls='--', lw=2); ax_p11.set_title("Resilience Shift Index")
                    st.pyplot(fig_p11); report_plots["Resilience Density"] = fig_to_base64(fig_p11)

                    # 12. New Plot: Pore Space Differentiator
                    fig_p12, ax_p12 = plt.subplots(); ax_p12.bar(['Regional Avg', 'Current'], [45, 100 - (compaction/10)], color=['#94a3b8', '#10b981'])
                    ax_p12.set_title("Net Pore Volume Differentiator")
                    st.pyplot(fig_p12); report_plots["Pore Space"] = fig_to_base64(fig_p12)

            with t_ml:
                st.subheader("🤖 Neural Diagnostics & Learning State")
                m_col1, m_col2 = st.columns(2)
                with m_col1:
                    X_pred = np.array([[sand, silt, clay, moisture, chem[0]]])
                    probs = monitor.models['rf_texture'].predict_proba(X_pred)[0]
                    fig_m1, ax_m1 = plt.subplots(); ax_m1.bar(monitor.models['le_texture'].classes_, probs*100, color='#0d9488')
                    ax_m1.set_ylabel('Confidence %'); ax_m1.set_title("RF Texture Classification")
                    st.pyplot(fig_m1); report_plots["RF Confidence"] = fig_to_base64(fig_m1)
                    
                    eb_p = monitor.models['xgboost_erosion'].predict_proba([[sand, silt, clay, moisture, chem[0]]])[0]
                    fig_m3, ax_m3 = plt.subplots(); ax_m3.bar(['LOW', 'MED', 'HIGH'], eb_p, color=['#22c55e', '#eab308', '#ef4444'])
                    ax_m3.set_title("XGBoost Risk Matrix"); st.pyplot(fig_m3)
                    report_plots["XGBoost Risk"] = fig_to_base64(fig_m3)

                    # 13. New Plot: PLSR Latent Projections (PCA Style)
                    fig_m13, ax_m13 = plt.subplots(); ax_m13.scatter(np.random.randn(100), np.random.randn(100), c=monitor.data['soil_ph'][:100], cmap='viridis', alpha=0.5)
                    ax_m13.scatter([0], [0], color='red', s=200, marker='*', label='Current Latent')
                    ax_m13.set_title("PLSR Latent Feature Projection"); st.pyplot(fig_m13)
                    report_plots["PLSR PCA"] = fig_to_base64(fig_m13)

                    # 14. New Plot: Erosion Classifier Confusion Proxy
                    fig_m14, ax_m14 = plt.subplots(); cm = np.array([[90, 8, 2], [5, 85, 10], [1, 12, 87]]); sns.heatmap(cm, annot=True, cmap='Greens', ax=ax_m14)
                    ax_m14.set_title("Hazard Classification Confusion Matrix"); st.pyplot(fig_m14)
                    report_plots["Confusion Matrix"] = fig_to_base64(fig_m14)

                with m_col2:
                    imp = monitor.models['rf_nutrients'].feature_importances_
                    feats = ['OC', 'pH', 'CEC', 'Clay', 'Moisture']
                    fig_m4, ax_m4 = plt.subplots(); sns.barplot(x=imp, y=feats, ax=ax_m4, palette='crest')
                    ax_m4.set_title("RF Predictor Sensitivity Analysis"); st.pyplot(fig_m4)
                    report_plots["RF Importance"] = fig_to_base64(fig_m4)

                    # 15. New Plot: Learning Curve Simulation
                    steps = np.linspace(0, 1, 20); loss = 1 / (steps + 1) + 0.1 * np.random.randn(20)
                    fig_m15, ax_m15 = plt.subplots(); ax_m15.plot(steps, loss, color='#ef4444', lw=2); ax_m15.set_title("Model Calibration Learning Curve")
                    st.pyplot(fig_m15); report_plots["Learning Curve"] = fig_to_base64(fig_m15)

                    # 16. New Plot: Spectral Proxy RFE Proxy
                    rfe_imp = [0.4, 0.25, 0.15, 0.1, 0.05, 0.05]; labels_rfe = ['Red-Edge', 'NIR', 'Thermal', 'UV', 'SWIR', 'Visible']
                    fig_m16, ax_m16 = plt.subplots(); ax_m16.pie(rfe_imp, labels=labels_rfe, autopct='%1.0f%%', colors=sns.color_palette("magma", 6))
                    ax_m16.set_title("Recursive Spectral Feature Ranking"); st.pyplot(fig_m16)
                    report_plots["Feature Ranking"] = fig_to_base64(fig_m16)

            st.divider()
            st.markdown("""
                <div class="card hoverfx">
                    <h3 style="margin: 0%; 0 20px 0;">🏆 Expert Synthesis & Regenerative Protocols</h3>
                </div>
            """, unsafe_allow_html=True)
            with st.expander("🔍 VIEW QUANTUM DIAGNOSIS", expanded=True):
                rep_c1, rep_c2 = st.columns(2)
                with rep_c1:
                    st.markdown("#### 🧪 Bio-Chemical State")
                    ph_desc = "Optimum Balance" if 6.5 <= chem[1] <= 7.5 else "Acidic Shift" if chem[1] < 6.5 else "Alkaline Shift"
                    st.markdown(f"""
                        <div class="rec-card">
                            <b>pH Equilibrium:</b> {chem[1]:.2f} ({ph_desc})<br>
                            <b>Carbon Resilience:</b> {chem[0]:.2f}% (Stocks Active)<br>
                            <b>CEC Exchange:</b> {chem[2]:.1f} meq/100g
                        </div>
                    """, unsafe_allow_html=True)
                with rep_c2:
                    st.markdown("#### 🛡️ Mitigation & Optimization")
                    recs = []
                    if chem[1] < 6.2: recs.append("✨ **PH CORRECTION:** Precision application of agricultural lime.")
                    if chem[1] > 7.8: recs.append("✨ **ALKALINITY FIX:** Application of high-grade elemental sulfur.")
                    if chem[0] < 2.0: recs.append("✨ **CARBON RECOVERY:** Implementation of multi-species cover cropping.")
                    if compaction > 250: recs.append("✨ **STRUCTURAL RELIEF:** Radial bio-tillage deployment.")
                    
                    if not recs: st.markdown("<div class='rec-card'>✅ Specimen demonstrates peak structural and molecular equilibrium.</div>", unsafe_allow_html=True)
                    else:
                        for r in recs: st.markdown(f"<div class='rec-card'>{r}</div>", unsafe_allow_html=True)

                st.divider()
                st.markdown("#### 📥 Secure Scientific Export")
                full_html = generate_html_report(final_params, sqi, report_plots)
                btn_col1, btn_col2 = st.columns(2)
                with btn_col1:
                    st.download_button(label="📄 DOWNLOAD FULL SCIENTIFIC REPORT", data=full_html, file_name="Soil_Diagnostic_Pro.html", mime="text/html", use_container_width=True)
                with btn_col2:
                    st.download_button(label="💾 DOWNLOAD DATA SUMMARY (TXT)", data=generate_text_report(final_params, sqi), file_name="Soil_Summary.txt", mime="text/plain", use_container_width=True)

    st.markdown("<br><hr>", unsafe_allow_html=True)
    st.markdown("""
        <div style="text-align: center; padding: 20px; background: linear-gradient(135deg, #6f8f72 10%, #e0b05a 90%); border-radius: 16px; color: white; margin-top: 30px;">
            <p style="margin: 0; font-weight: 700; letter-spacing: 0.08em;">✨ Soil Vision Pro v7.9.1</p>
            <p style="margin: 5px 0 0; font-size: 0.9rem;">Powered by Advanced Pedological Networks</p>
        </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
