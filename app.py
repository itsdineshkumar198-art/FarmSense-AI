"""
app.py
------
FarmSense AI — Intelligent Crop Advisory Platform
Streamlit web application.

Run:
    streamlit run app.py
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import load_artifacts, predict_crop, get_soil_insight, validate_inputs
from profitability import compute_profitability, get_all_crops_profitability

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="FarmSense AI",
    page_icon="🌻",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #0D1B2A;
    color: #E8EDF2;
}

section[data-testid="stSidebar"] {
    background-color: #0D1B2A;
}

.top-header {
    background: linear-gradient(100deg, #1A2E44 0%, #0D1B2A 100%);
    border-bottom: 3px solid #F5A623;
    padding: 18px 32px;
    border-radius: 12px;
    margin-bottom: 24px;
}

.result-banner {
    background: #1A2E44;
    border: 2px solid #F5A623;
    border-radius: 14px;
    padding: 24px;
    text-align: center;
    margin-top: 20px;
    margin-bottom: 20px;
}

.crop-name {
    font-size: 2.4rem;
    font-weight: 700;
    color: #F5A623;
}

.section-card {
    background: #1A2E44;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 16px;
    border: 1px solid #2A4060;
}

.metric-label {
    font-size: 0.8rem;
    color: #8BA3BF;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

.metric-value {
    font-size: 1.5rem;
    font-weight: 700;
    color: #F5A623;
}

div[data-testid="stNumberInput"] label,
div[data-testid="stSlider"] label {
    color: #CBD5E1 !important;
    font-weight: 600;
}

div[data-testid="stButton"] button {
    background: linear-gradient(90deg, #F5A623, #E8870A);
    color: #0D1B2A;
    border: none;
    font-weight: 700;
    font-size: 1.05rem;
    padding: 0.6rem 2rem;
    border-radius: 8px;
    width: 100%;
    transition: opacity 0.2s;
}

div[data-testid="stButton"] button:hover {
    opacity: 0.88;
}

.stAlert {
    border-radius: 10px;
}

.stTabs [data-baseweb="tab"] {
    color: #8BA3BF;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    color: #F5A623 !important;
    border-bottom: 2px solid #F5A623;
}

/* Make dataframes readable on dark bg */
.stDataFrame {
    background-color: #1A2E44;
}
</style>
""", unsafe_allow_html=True)


# ── Load model artifacts ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading AI model …")
def load_model():
    return load_artifacts()


def main():
    # ── Header ─────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="top-header">
        <h1 style="margin:0; color:#F5A623; font-size:1.9rem;">🌻 FarmSense AI</h1>
        <p style="margin:4px 0 0 0; color:#8BA3BF; font-size:0.95rem;">
            Intelligent Crop Advisory Platform — Enter your soil & climate data to get personalised crop recommendations.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Check model exists ─────────────────────────────────────────────────────
    if not os.path.exists(os.path.join("models", "crop_model.pkl")):
        st.error(
            "⚠️ Model files not found. Please run **`python train_model.py`** first "
            "to train and save the model, then restart this app."
        )
        st.code("python train_model.py", language="bash")
        st.stop()

    model, scaler, le, summary = load_model()

    # ── Tabs ───────────────────────────────────────────────────────────────────
    tab_predict, tab_ranking, tab_model = st.tabs([
        "🌱 Crop Prediction", "📊 Full Crop Ranking", "🤖 Model Info"
    ])

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1 — CROP PREDICTION
    # ══════════════════════════════════════════════════════════════════════════
    with tab_predict:
        st.markdown("### Enter Soil & Climate Parameters")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**🌿 Soil Nutrients**")
            N = st.number_input("Nitrogen (N) — mg/kg", min_value=0, max_value=200,
                                value=90, step=1, help="Soil nitrogen content (0–200 mg/kg)")
            P = st.number_input("Phosphorus (P) — mg/kg", min_value=0, max_value=200,
                                value=42, step=1, help="Soil phosphorus content (0–200 mg/kg)")
            K = st.number_input("Potassium (K) — mg/kg", min_value=0, max_value=200,
                                value=43, step=1, help="Soil potassium content (0–200 mg/kg)")
            ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0,
                                 value=6.5, step=0.1, format="%.1f")

        with col2:
            st.markdown("**🌡️ Climate**")
            temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0,
                                          value=25.0, step=0.5, format="%.1f")
            humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0,
                                       value=70.0, step=0.5, format="%.1f")
            rainfall = st.number_input("Rainfall (mm/year)", min_value=0.0, max_value=4000.0,
                                       value=200.0, step=5.0, format="%.1f")

        with col3:
            st.markdown("**📌 Input Summary**")
            st.markdown(f"""
            <div class="section-card">
                <div class="metric-label">Nitrogen</div>
                <div class="metric-value">{N} mg/kg</div>
                <div class="metric-label" style="margin-top:10px;">Phosphorus</div>
                <div class="metric-value">{P} mg/kg</div>
                <div class="metric-label" style="margin-top:10px;">Potassium</div>
                <div class="metric-value">{K} mg/kg</div>
                <div class="metric-label" style="margin-top:10px;">pH / Temp / Humidity</div>
                <div class="metric-value">{ph:.1f} / {temperature:.1f}°C / {humidity:.1f}%</div>
                <div class="metric-label" style="margin-top:10px;">Rainfall</div>
                <div class="metric-value">{rainfall:.1f} mm</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        predict_btn = st.button("🔍 Analyse & Recommend Crop", use_container_width=True)

        if predict_btn:
            # Validate inputs
            is_valid, errors = validate_inputs(N, P, K, temperature, humidity, ph, rainfall)
            if not is_valid:
                for err in errors:
                    st.error(f"❌ {err}")
                st.stop()

            with st.spinner("Running AI analysis …"):
                best_crop, top3 = predict_crop(model, scaler, le,
                                               N, P, K, temperature, humidity, ph, rainfall)
                profit_data = compute_profitability(top3, temperature, rainfall)
                soil_note   = get_soil_insight(best_crop, N, P, K, ph)

            # ── Best crop banner ───────────────────────────────────────────────
            st.markdown(f"""
            <div class="result-banner">
                <div style="color:#8BA3BF; font-size:0.9rem; margin-bottom:6px;">
                    ✅ RECOMMENDED CROP FOR YOUR CONDITIONS
                </div>
                <div class="crop-name">🌾 {best_crop.upper()}</div>
                <div style="color:#8BA3BF; margin-top:8px; font-size:0.9rem;">
                    Model confidence: <strong style="color:#F5A623;">{top3[0][1]:.1f}%</strong>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # ── Soil insight ───────────────────────────────────────────────────
            st.info(f"🔬 **Soil Insight:** {soil_note}")

            # ── Top 3 & Profitability ──────────────────────────────────────────
            st.markdown("### Top-3 Crop Candidates & Profitability")

            r1, r2, r3 = st.columns(3)
            for col_obj, rec in zip([r1, r2, r3], profit_data):
                medal = ["🥇", "🥈", "🥉"][profit_data.index(rec)]
                with col_obj:
                    st.markdown(f"""
                    <div class="section-card" style="text-align:center;">
                        <div style="font-size:1.6rem;">{medal}</div>
                        <div style="font-weight:700; font-size:1.1rem; color:#F5A623; margin:6px 0;">
                            {rec['Crop'].title()}
                        </div>
                        <div class="metric-label">Profitability Score</div>
                        <div class="metric-value">{rec['Profitability Score']}</div>
                        <div style="margin-top:10px; font-size:0.82rem; color:#8BA3BF; line-height:1.8;">
                            Confidence: {rec['Confidence (%)']}%<br>
                            Market Price: {rec['Market Price Score']}/100<br>
                            Yield Score: {rec['Yield Score']}/100<br>
                            Rainfall Fit: {rec['Rainfall Fit (%)']}/100<br>
                            Temp Fit: {rec['Temp Fit (%)']}/100
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            # ── Radar / bar chart ──────────────────────────────────────────────
            st.markdown("### Score Breakdown")
            categories = ["Confidence (%)", "Market Price Score",
                          "Yield Score", "Rainfall Fit (%)", "Temp Fit (%)"]

            fig = go.Figure()
            colors_list = ["#F5A623", "#60A5FA", "#34D399"]
            for i, rec in enumerate(profit_data):
                values = [rec[c] for c in categories]
                fig.add_trace(go.Bar(
                    name=rec["Crop"].title(),
                    x=categories,
                    y=values,
                    marker_color=colors_list[i],
                ))

            fig.update_layout(
                barmode="group",
                paper_bgcolor="#0D1B2A",
                plot_bgcolor="#1A2E44",
                font=dict(color="#E8EDF2"),
                legend=dict(bgcolor="#1A2E44"),
                margin=dict(t=30, b=10),
                yaxis=dict(range=[0, 105], gridcolor="#2A4060"),
                xaxis=dict(gridcolor="#2A4060"),
            )
            st.plotly_chart(fig, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 2 — FULL RANKING
    # ══════════════════════════════════════════════════════════════════════════
    with tab_ranking:
        st.markdown("### Full Crop Profitability Ranking")
        st.caption("Uses your last-entered soil & climate values. Enter values on the Prediction tab first, then view rankings here.")

        if st.button("📊 Generate Full Ranking", use_container_width=True):
            with st.spinner("Scoring all crops …"):
                all_scores = get_all_crops_profitability(
                    model, scaler, le,
                    N, P, K, temperature, humidity, ph, rainfall
                )

            df_rank = pd.DataFrame(all_scores).reset_index(drop=True)
            df_rank.index += 1  # 1-based rank

            # Plotly horizontal bar
            fig2 = px.bar(
                df_rank.head(15),
                x="Profitability Score",
                y="Crop",
                orientation="h",
                color="Profitability Score",
                color_continuous_scale=["#1A3C5E", "#F5A623"],
                title="Top 15 Crops by Profitability Score",
            )
            fig2.update_layout(
                paper_bgcolor="#0D1B2A",
                plot_bgcolor="#1A2E44",
                font=dict(color="#E8EDF2"),
                yaxis=dict(autorange="reversed"),
                coloraxis_showscale=False,
                margin=dict(t=50, b=10),
            )
            st.plotly_chart(fig2, use_container_width=True)

            st.dataframe(
                df_rank.style.background_gradient(
                    subset=["Profitability Score"], cmap="YlOrBr"
                ),
                use_container_width=True,
                height=500,
            )

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 3 — MODEL INFO
    # ══════════════════════════════════════════════════════════════════════════
    with tab_model:
        st.markdown("### Model Evaluation Summary")

        best_name = summary.get("best_model_name", "N/A")
        best_acc  = summary.get("best_accuracy", 0)

        m1, m2 = st.columns(2)
        m1.metric("Best Model", best_name)
        m2.metric("Test Accuracy", f"{best_acc * 100:.2f}%")

        # Model comparison chart
        comp_img = os.path.join("outputs", "model_comparison.png")
        if os.path.exists(comp_img):
            st.image(comp_img, caption="Model Accuracy Comparison", use_container_width=True)

        # Feature importance
        feat_img = os.path.join("outputs", "feature_importance.png")
        if os.path.exists(feat_img):
            st.image(feat_img, caption="Feature Importance — Gradient Boosting", use_container_width=True)

        # Confusion matrix
        cm_img = os.path.join("outputs", "confusion_matrix.png")
        if os.path.exists(cm_img):
            st.image(cm_img, caption=f"Confusion Matrix — {best_name}", use_container_width=True)

        # Per-model accuracy table
        results_data = summary.get("results", {})
        if results_data:
            st.markdown("#### Per-Model Accuracy")
            rows = [{"Model": n, "Accuracy": f"{v['accuracy']*100:.2f}%"}
                    for n, v in results_data.items()]
            st.table(pd.DataFrame(rows))

        # Classification report (expandable)
        for model_name, res in results_data.items():
            with st.expander(f"Classification Report — {model_name}"):
                st.text(res.get("report", "Not available"))

    # ── Footer ─────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        "<p style='text-align:center; color:#3A5070; font-size:0.8rem;'>"
        "FarmSense AI · Market prices are illustrative 2024 reference figures. "
        "Replace with live data for production use."
        "</p>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()