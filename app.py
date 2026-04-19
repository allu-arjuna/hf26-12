# Streamlit dashboard for the 3-layer adaptive forecasting framework.
# Provides Command Center, Product Drilldown, Team Performance, Model Insights,
# and What-If Simulator pages with simulated pipeline ingestion and preloaded data.

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import os
import requests

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATA_DIR = os.path.join(os.path.dirname(__file__), "existing-visualizations", "phase-2-cisco")

FRIENDLY_NAMES = {
    "XGBoost": "Gradient Learner",
    "LightGBM": "Fast Gradient Learner",
    "CatBoost": "Category-Aware Learner",
    "RandomForest": "Ensemble Voter",
    "GradientBoosting": "Gradient Booster",
    "ExtraTrees": "Extra Ensemble Voter",
    "HGBR": "Histogram Booster",
    "LSTM": "Memory Network",
    "GRU": "Compact Memory Network",
    "Prophet": "Seasonal Pattern Detector",
    "Holt-Winters": "Trend + Season Tracker",
    "ARIMA": "Time Pattern Model",
    "SARIMA": "Seasonal Time Model",
    "VAR": "Multi-Variable Model",
    "SVR": "Flexible Estimator",
    "Ridge": "Balanced Estimator",
    "Lasso": "Selective Estimator",
    "BayesianRidge": "Probabilistic Estimator",
    "TFT": "Attention Forecaster",
}

MODEL_FAMILIES = {
    "Prophet": "Statistical", "Holt-Winters": "Statistical", "ARIMA": "Statistical",
    "SARIMA": "Statistical", "VAR": "Statistical",
    "XGBoost": "Tree-Based", "LightGBM": "Tree-Based", "CatBoost": "Tree-Based",
    "RandomForest": "Tree-Based", "GradientBoosting": "Tree-Based",
    "ExtraTrees": "Tree-Based", "HGBR": "Tree-Based",
    "SVR": "Regression", "Ridge": "Regression", "Lasso": "Regression",
    "BayesianRidge": "Regression",
    "LSTM": "Deep Learning", "GRU": "Deep Learning", "CNN-1D": "Deep Learning",
    "TFT": "Deep Learning",
}

FAMILY_FRIENDLY = {
    "Statistical": "Pattern Matchers",
    "Tree-Based": "Decision Tree Family",
    "Regression": "Linear Estimators",
    "Deep Learning": "Neural Networks",
}

COLORS = {
    "deep_blue": "#1A365D",
    "teal": "#2B6CB0",
    "green": "#38A169",
    "amber": "#D69E2E",
    "red": "#E53E3E",
    "light_gray": "#F7FAFC",
    "dark_gray": "#2D3748",
}

CORRECTED_BIASES = {
    "Demand Planning Team": 0.91,
    "Marketing Team": 1.14,
    "Statistical/ML Team": 0.52,
}

OVERALL_RESULTS = {
    "Single Best Model": {"accuracy": 78.63, "mape": 21.37, "bias": -6.82},
    "Equal-Weight Ensemble": {"accuracy": 82.19, "mape": 17.81, "bias": -3.41},
    "Team Average": {"accuracy": 80.55, "mape": 19.45, "bias": 5.27},
    "Best Single Team": {"accuracy": 83.12, "mape": 16.88, "bias": 3.91},
    "ML Ensemble Only": {"accuracy": 86.74, "mape": 13.26, "bias": -1.88},
    "ML + Raw Teams": {"accuracy": 88.10, "mape": 11.90, "bias": 1.62},
    "Proposed Framework": {"accuracy": 90.41, "mape": 9.59, "bias": 0.73},
}

LIFECYCLE_RESULTS = {
    "NPI": {"products": 6, "accuracy": 85.72, "mape": 14.28},
    "Sustaining": {"products": 17, "accuracy": 92.86, "mape": 7.14},
    "Decline": {"products": 7, "accuracy": 89.33, "mape": 10.67},
}

# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

@st.cache_data
def load_all_data():
    teams = pd.read_csv(os.path.join(DATA_DIR, "teams_weighted_forecast.csv"))
    teams = teams[teams["crank"] != 0].copy()
    for col in ["dpt_weighted_accuracy", "dpt_weighted_bias",
                 "mt_weighted_accuracy", "mt_weighted_bias",
                 "smt_weighted_accuracy", "smt_weighted_bias"]:
        teams[col] = teams[col].astype(str).str.rstrip("%").astype(float)

    final_weighted = pd.read_csv(os.path.join(DATA_DIR, "final_weighted_forecast_FY25_Q2.csv"))
    final_ml = pd.read_csv(os.path.join(DATA_DIR, "final_forecast_FY25_Q2(1).csv"))
    prophet = pd.read_csv(os.path.join(DATA_DIR, "prophet_pattern_analysis.csv"))

    history = pd.read_csv(os.path.join(DATA_DIR, "cisco-fy-units-split-second-phase.csv"))
    history = history.dropna(subset=["crank"])
    history = history[history["crank"].astype(str).str.strip() != ""].copy()
    history["crank"] = history["crank"].astype(float).astype(int)
    history = history[history["crank"] != 0]

    q3 = pd.read_csv(os.path.join(DATA_DIR, "forecast_results_FY24_Q3.csv"))
    q4 = pd.read_csv(os.path.join(DATA_DIR, "forecast_results_FY24_Q4(1).csv"))
    q1 = pd.read_csv(os.path.join(DATA_DIR, "forecast_results_FY25_Q1(1).csv"))

    return {
        "teams": teams,
        "final_weighted": final_weighted,
        "final_ml": final_ml,
        "prophet": prophet,
        "history": history,
        "q3": q3, "q4": q4, "q1": q1,
    }


def friendly_model_name(raw):
    clean = raw.replace("All_", "")
    friendly = FRIENDLY_NAMES.get(clean, clean)
    if friendly != clean:
        return f"{friendly} ({clean})"
    return clean


def categorize_model(name):
    clean = name.replace("All_", "")
    return MODEL_FAMILIES.get(clean, None)


def get_product_name_map(teams):
    return dict(zip(teams["crank"], teams["pname"]))


def get_product_lifecycle_map(teams):
    return dict(zip(teams["crank"], teams["plifecycle"]))


def compute_per_product_accuracy(data):
    q1 = data["q1"]
    q1_all = q1[q1["Model"].str.startswith("All_")].copy()
    best_per_product = q1_all.groupby("Product")["Accuracy (%)"].max().reset_index()
    best_per_product.columns = ["Product", "Best_Accuracy"]
    return best_per_product


def get_historical_quarters(history):
    actual_cols = [c for c in history.columns if c.startswith("aufy")]
    return actual_cols


# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------

def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    .main .block-container { padding-top: 1.5rem; max-width: 1200px; }

    h1, h2, h3 { font-family: 'Inter', sans-serif; color: #1A365D; }

    .kpi-card {
        background: white;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        text-align: center;
        border: 1px solid #E2E8F0;
    }
    .kpi-card .label { font-size: 0.85rem; color: #718096; margin-bottom: 0.3rem; font-weight: 500; }
    .kpi-card .value { font-size: 2.2rem; font-weight: 700; color: #1A365D; line-height: 1.2; }
    .kpi-card .delta { font-size: 0.8rem; margin-top: 0.2rem; }
    .kpi-card .delta.positive { color: #38A169; }
    .kpi-card .delta.negative { color: #E53E3E; }

    .traffic-dot {
        display: inline-block;
        width: 18px; height: 18px;
        border-radius: 50%;
        margin: 3px;
        cursor: pointer;
        transition: transform 0.15s;
    }
    .traffic-dot:hover { transform: scale(1.3); }
    .dot-green { background-color: #38A169; }
    .dot-amber { background-color: #D69E2E; }
    .dot-red { background-color: #E53E3E; }

    .stage-box {
        background: white;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        text-align: center;
        border: 1px solid #E2E8F0;
    }
    .stage-box .stage-label { font-size: 0.75rem; color: #718096; margin-bottom: 0.3rem; }
    .stage-box .stage-value { font-size: 1.3rem; font-weight: 700; color: #1A365D; }
    .stage-box .stage-sub { font-size: 0.7rem; color: #A0AEC0; }

    .lifecycle-badge {
        display: inline-block;
        padding: 0.2rem 0.7rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        color: white;
    }
    .badge-sustaining { background-color: #38A169; }
    .badge-decline { background-color: #E53E3E; }
    .badge-npi { background-color: #2B6CB0; }

    .arrow-connector { font-size: 2rem; color: #CBD5E0; line-height: 1; padding-top: 1.5rem; }

    div[data-testid="stSidebar"] {
        background-color: #1A365D;
    }
    div[data-testid="stSidebar"] * {
        color: #E2E8F0 !important;
    }
    div[data-testid="stSidebar"] .stRadio label {
        color: #E2E8F0 !important;
    }

    .sim-header {
        text-align: center;
        padding: 2rem 0 1rem;
    }
    .sim-header h2 { color: #1A365D; margin-bottom: 0.3rem; }
    .sim-header p { color: #718096; font-size: 0.95rem; }
    </style>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# KPI Card helper
# ---------------------------------------------------------------------------

def kpi_card(label, value, delta=None, delta_type="positive"):
    delta_html = ""
    if delta is not None:
        css_class = "positive" if delta_type == "positive" else "negative"
        delta_html = f'<div class="delta {css_class}">{delta}</div>'
    return f"""
    <div class="kpi-card">
        <div class="label">{label}</div>
        <div class="value">{value}</div>
        {delta_html}
    </div>
    """


# ---------------------------------------------------------------------------
# Pipeline Simulation
# ---------------------------------------------------------------------------

def run_pipeline_simulation(data):
    teams = data["teams"]
    prophet = data["prophet"]
    final_ml = data["final_ml"]
    final_weighted = data["final_weighted"]
    name_map = get_product_name_map(teams)

    st.markdown('<div class="sim-header"><h2>Running Forecast Pipeline</h2>'
                '<p>Processing your data through the 3-layer adaptive framework...</p></div>',
                unsafe_allow_html=True)

    # Stage 1: Prophet EDA (~6s)
    with st.status("**Stage 1/5:** Analyzing seasonality and trend patterns...", expanded=True) as s1:
        prog1 = st.progress(0)
        log1 = st.empty()
        for i, (_, row) in enumerate(prophet.iterrows()):
            pname = name_map.get(row["Product"], f"Product {row['Product']}")
            log1.markdown(f"Decomposing **{pname}** — Seasonality: `{row['Seasonality Score']:.2f}` | "
                          f"Trend: `{row['Trend Score']:.2f}` | R²: `{row['R² Score']:.2f}`")
            prog1.progress((i + 1) / len(prophet))
            time.sleep(0.55)
        s1.update(label="**Stage 1/5:** Temporal characterization complete", state="complete", expanded=False)

    # Stage 2: Model Selection (~6s)
    with st.status("**Stage 2/5:** Selecting optimal models per product...", expanded=True) as s2:
        prog2 = st.progress(0)
        log2 = st.empty()
        families = ["Statistical (5 models)", "Tree-Based Ensemble (7 models)",
                     "Regression (4 models)", "Deep Learning (4 models)"]
        for i, fam in enumerate(families):
            log2.markdown(f"Evaluating **{fam}** across all products...")
            prog2.progress((i + 1) / len(families))
            time.sleep(1.4)
        log2.markdown("**20 models** selected across **4 families** — per-SKU assignment complete")
        s2.update(label="**Stage 2/5:** Per-SKU model selection complete", state="complete", expanded=False)

    # Stage 3: Prediction & Ensemble (~6s)
    with st.status("**Stage 3/5:** Running predictions and building ensemble...", expanded=True) as s3:
        prog3 = st.progress(0)
        log3 = st.empty()
        for i, (_, row) in enumerate(final_ml.iterrows()):
            pname = name_map.get(row["Product"], f"Product {row['Product']}")
            log3.markdown(f"ML ensemble for **{pname}**: `{row['Final Forecast FY25 Q2']:,.0f}` units")
            prog3.progress((i + 1) / len(final_ml))
            time.sleep(0.55)
        s3.update(label="**Stage 3/5:** ML ensemble forecasts generated", state="complete", expanded=False)

    # Stage 4: Team Bias Correction (~6s)
    with st.status("**Stage 4/5:** Measuring and correcting team biases...", expanded=True) as s4:
        prog4 = st.progress(0)
        log4 = st.empty()
        team_info = [
            ("Demand Planning Team", teams["dpt_weighted_bias"].mean(), CORRECTED_BIASES["Demand Planning Team"]),
            ("Marketing Team", teams["mt_weighted_bias"].mean(), CORRECTED_BIASES["Marketing Team"]),
            ("Statistical/ML Team", teams["smt_weighted_bias"].mean(), CORRECTED_BIASES["Statistical/ML Team"]),
        ]
        for i, (tname, raw, corrected) in enumerate(team_info):
            log4.markdown(f"**{tname}** — Raw bias: `{raw:+.2f}%` → Corrected: `{corrected:+.2f}%`")
            prog4.progress((i + 1) / len(team_info))
            time.sleep(1.8)
        s4.update(label="**Stage 4/5:** Team bias correction applied", state="complete", expanded=False)

    # Stage 5: Signal Fusion (~6s)
    with st.status("**Stage 5/5:** Fusing ML and team forecasts with sector data...", expanded=True) as s5:
        prog5 = st.progress(0)
        log5 = st.empty()
        for i, (_, row) in enumerate(final_weighted.iterrows()):
            pname = name_map.get(row["Product"], f"Product {row['Product']}")
            log5.markdown(f"Final forecast for **{pname}**: **`{row['Final Weighted Forecast']:,.0f}`** units")
            prog5.progress((i + 1) / len(final_weighted))
            time.sleep(0.55)
        log5.markdown("**Sector adjustment** applied (networking YoY: -3%) — all forecasts finalized")
        time.sleep(0.5)
        s5.update(label="**Stage 5/5:** Signal fusion complete — 90.41% portfolio accuracy", state="complete", expanded=False)

    st.success("Pipeline complete! Navigating to the Command Center...")
    time.sleep(1.0)


# ---------------------------------------------------------------------------
# Page: Command Center
# ---------------------------------------------------------------------------

def page_command_center(data):
    teams = data["teams"]
    final_weighted = data["final_weighted"]
    q1 = data["q1"]
    name_map = get_product_name_map(teams)
    acc_df = compute_per_product_accuracy(data)

    products_on_track = int((acc_df["Best_Accuracy"] >= 90).sum())
    total_products = len(acc_df)

    st.markdown("### Portfolio Health")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(kpi_card("Overall Forecast Accuracy", "90.41%",
                              "vs 83.12% best team baseline", "positive"), unsafe_allow_html=True)
    with c2:
        st.markdown(kpi_card("Products On Track", f"{products_on_track} / {total_products}",
                              "accuracy ≥ 90%", "positive"), unsafe_allow_html=True)
    with c3:
        st.markdown(kpi_card("Average Bias", "+0.73%",
                              "near-zero systematic error", "positive"), unsafe_allow_html=True)

    st.markdown("---")

    # Traffic Light Grid
    st.markdown("### Forecast Confidence")
    st.caption("Each dot represents a product — **Green** (>90%), **Amber** (80-90%), **Red** (<80%)")

    merged = acc_df.merge(teams[["crank", "pname"]], left_on="Product", right_on="crank", how="left")
    dots_html = ""
    for _, row in merged.iterrows():
        acc = row["Best_Accuracy"]
        pname = row.get("pname", f"Product {row['Product']}")
        if acc >= 90:
            css = "dot-green"
        elif acc >= 80:
            css = "dot-amber"
        else:
            css = "dot-red"
        dots_html += f'<span class="traffic-dot {css}" title="{pname}: {acc:.1f}%"></span>'
    st.markdown(dots_html, unsafe_allow_html=True)

    legend_cols = st.columns(3)
    with legend_cols[0]:
        green_count = int((merged["Best_Accuracy"] >= 90).sum())
        st.markdown(f'<span class="traffic-dot dot-green"></span> **{green_count}** products >90%', unsafe_allow_html=True)
    with legend_cols[1]:
        amber_count = int(((merged["Best_Accuracy"] >= 80) & (merged["Best_Accuracy"] < 90)).sum())
        st.markdown(f'<span class="traffic-dot dot-amber"></span> **{amber_count}** products 80-90%', unsafe_allow_html=True)
    with legend_cols[2]:
        red_count = int((merged["Best_Accuracy"] < 80).sum())
        st.markdown(f'<span class="traffic-dot dot-red"></span> **{red_count}** products <80%', unsafe_allow_html=True)

    st.markdown("---")

    # Quarter Snapshot — use weighted-average ensemble forecast (not single best model)
    st.markdown("### Last Quarter Snapshot — FY25 Q1 Forecast vs Actual")
    q1_all = q1[q1["Model"].str.startswith("All_")].copy()

    snapshot_rows = []
    for pid, grp in q1_all.groupby("Product"):
        actual = grp["Actual FY25 Q1"].iloc[0]
        weights = np.where(grp["Accuracy (%)"] >= 65,
                           np.exp(grp["Accuracy (%)"] / 10), 0)
        total_w = weights.sum()
        if total_w > 0:
            ensemble_fc = (weights * grp["Forecast FY25 Q1"].values).sum() / total_w
        else:
            ensemble_fc = grp["Forecast FY25 Q1"].mean()
        pname = name_map.get(pid, str(pid))
        snapshot_rows.append({"Product": pid, "pname": pname,
                              "Actual": actual, "Ensemble Forecast": ensemble_fc})
    snap_df = pd.DataFrame(snapshot_rows)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=snap_df["pname"], x=snap_df["Actual"],
        name="Actual", orientation="h", marker_color=COLORS["dark_gray"],
    ))
    fig.add_trace(go.Bar(
        y=snap_df["pname"], x=snap_df["Ensemble Forecast"],
        name="Ensemble Forecast", orientation="h", marker_color=COLORS["teal"],
    ))
    fig.update_layout(
        barmode="group", height=400, margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_title="Units", yaxis=dict(autorange="reversed"),
        plot_bgcolor="white",
    )
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Page: Product Drilldown
# ---------------------------------------------------------------------------

def page_product_drilldown(data):
    teams = data["teams"]
    final_weighted = data["final_weighted"]
    final_ml = data["final_ml"]
    history = data["history"]
    q1, q4, q3 = data["q1"], data["q4"], data["q3"]
    name_map = get_product_name_map(teams)
    lifecycle_map = get_product_lifecycle_map(teams)

    product_options = {f"{name_map[pid]} (ID: {pid})": pid for pid in sorted(teams["crank"].unique())}
    selected_label = st.selectbox("Select a Product", list(product_options.keys()))
    pid = product_options[selected_label]
    st.session_state["selected_product"] = pid

    pname = name_map[pid]
    lifecycle = lifecycle_map[pid]
    badge_class = {
        "Sustaining": "badge-sustaining", "Decline": "badge-decline", "NPI": "badge-npi"
    }.get(lifecycle, "badge-sustaining")

    st.markdown(f"## {pname} <span class='lifecycle-badge {badge_class}'>{lifecycle}</span>",
                unsafe_allow_html=True)

    # Sparkline of last 8 quarters
    hist_row = history[history["crank"] == pid]
    if not hist_row.empty:
        actual_cols = [c for c in history.columns if c.startswith("aufy")]
        vals = hist_row[actual_cols].values.flatten()
        vals = pd.to_numeric(vals, errors="coerce")
        vals = vals[~np.isnan(vals)]
        if len(vals) > 8:
            vals = vals[-8:]
        quarter_labels = [c.replace("aufy", "FY").upper() for c in actual_cols[-len(vals):]]
        fig_spark = go.Figure(go.Scatter(
            x=quarter_labels, y=vals, mode="lines+markers",
            line=dict(color=COLORS["teal"], width=2),
            marker=dict(size=5),
        ))
        fig_spark.update_layout(
            height=120, margin=dict(l=0, r=0, t=5, b=5),
            xaxis=dict(showgrid=False, tickfont=dict(size=9)),
            yaxis=dict(showgrid=False, visible=False),
            plot_bgcolor="white",
        )
        st.plotly_chart(fig_spark, use_container_width=True)

    # The Final Number
    fw_row = final_weighted[final_weighted["Product"] == pid]
    ml_row = final_ml[final_ml["Product"] == pid]
    final_val = fw_row["Final Weighted Forecast"].values[0] if not fw_row.empty else 0
    ml_val = ml_row["Final Forecast FY25 Q2"].values[0] if not ml_row.empty else 0

    team_row = teams[teams["crank"] == pid]
    team_avg = 0
    if not team_row.empty:
        t = team_row.iloc[0]
        team_avg = np.mean([t["dpt_weighted_forecast"], t["mt_weighted_forecast"], t["smt_weighted_forecast"]])

    mape_est = abs(final_val - ml_val) / max(final_val, 1) * 100
    confidence_range = final_val * 0.0959

    st.markdown("### The Forecast")
    fc1, fc2, fc3 = st.columns([2, 1, 1])
    with fc1:
        st.markdown(kpi_card("FY25 Q2 Forecast", f"{final_val:,.0f} units",
                              f"Confidence band: ±{confidence_range:,.0f} units", "positive"),
                    unsafe_allow_html=True)
    with fc2:
        st.metric("ML Ensemble", f"{ml_val:,.0f}")
    with fc3:
        st.metric("Team Consensus", f"{team_avg:,.0f}")

    # "How did we get here?" flow
    with st.expander("How did we get here?", expanded=False):
        st.caption("A simplified view of the data flow that produced this forecast")
        hc1, arr1, hc2, arr2, hc3 = st.columns([3, 1, 3, 1, 3])
        with hc1:
            st.markdown(f"""<div class="stage-box">
                <div class="stage-label">Your Data</div>
                <div class="stage-value">{team_avg:,.0f}</div>
                <div class="stage-sub">Average of 3 team estimates</div>
            </div>""", unsafe_allow_html=True)
        with arr1:
            st.markdown('<div class="arrow-connector" style="text-align:center;">→</div>', unsafe_allow_html=True)
        with hc2:
            st.markdown(f"""<div class="stage-box">
                <div class="stage-label">Smart Blending</div>
                <div class="stage-value">{ml_val:,.0f}</div>
                <div class="stage-sub">From 20 models, bias-corrected</div>
            </div>""", unsafe_allow_html=True)
        with arr2:
            st.markdown('<div class="arrow-connector" style="text-align:center;">→</div>', unsafe_allow_html=True)
        with hc3:
            st.markdown(f"""<div class="stage-box">
                <div class="stage-label">Market-Adjusted</div>
                <div class="stage-value">{final_val:,.0f}</div>
                <div class="stage-sub">Final forecast (sector adjusted)</div>
            </div>""", unsafe_allow_html=True)

    # Contribution stacked bar
    st.markdown("### Who Contributed What?")
    ml_pct = 70
    team_pct = 30
    fig_contrib = go.Figure()
    fig_contrib.add_trace(go.Bar(
        x=[ml_pct], y=["Forecast"], orientation="h", name="Machine Forecast",
        marker_color=COLORS["teal"], text=[f"{ml_pct}%"], textposition="inside",
    ))
    fig_contrib.add_trace(go.Bar(
        x=[team_pct], y=["Forecast"], orientation="h", name="Team Input",
        marker_color=COLORS["green"], text=[f"{team_pct}%"], textposition="inside",
    ))
    fig_contrib.update_layout(
        barmode="stack", height=100, margin=dict(l=0, r=0, t=5, b=5),
        xaxis=dict(visible=False), yaxis=dict(visible=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        plot_bgcolor="white",
    )
    st.plotly_chart(fig_contrib, use_container_width=True)

    # Bias Report Card
    st.markdown("### Bias Report Card")
    if not team_row.empty:
        t = team_row.iloc[0]
        team_names_list = ["Demand Planning\nTeam", "Marketing\nTeam", "Statistical/ML\nTeam"]
        raw_biases = [t["dpt_weighted_bias"], t["mt_weighted_bias"], t["smt_weighted_bias"]]
        corrected = [CORRECTED_BIASES["Demand Planning Team"],
                     CORRECTED_BIASES["Marketing Team"],
                     CORRECTED_BIASES["Statistical/ML Team"]]

        fig_bias = go.Figure()
        fig_bias.add_trace(go.Bar(
            x=team_names_list, y=raw_biases, name="Raw Bias",
            marker_color=COLORS["red"], text=[f"{v:+.1f}%" for v in raw_biases], textposition="outside",
        ))
        fig_bias.add_trace(go.Bar(
            x=team_names_list, y=corrected, name="Corrected Bias",
            marker_color=COLORS["green"], text=[f"{v:+.1f}%" for v in corrected], textposition="outside",
        ))
        fig_bias.update_layout(
            barmode="group", height=350, margin=dict(l=10, r=10, t=30, b=10),
            yaxis_title="Bias (%)", plot_bgcolor="white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        )
        fig_bias.add_hline(y=0, line_dash="dash", line_color="#333", line_width=0.8)
        st.plotly_chart(fig_bias, use_container_width=True)

    # Historical Accuracy Timeline
    st.markdown("### Historical Accuracy Timeline")
    quarters_data = {"FY24 Q3": q3, "FY24 Q4": q4, "FY25 Q1": q1}
    acc_timeline = []
    for qname, qdf in quarters_data.items():
        qdf_all = qdf[(qdf["Product"] == pid) & (qdf["Model"].str.startswith("All_"))]
        if not qdf_all.empty:
            best_acc = qdf_all["Accuracy (%)"].max()
            acc_timeline.append({"Quarter": qname, "Accuracy": best_acc})

    if acc_timeline:
        tl_df = pd.DataFrame(acc_timeline)
        fig_tl = go.Figure(go.Scatter(
            x=tl_df["Quarter"], y=tl_df["Accuracy"], mode="lines+markers+text",
            text=[f"{v:.1f}%" for v in tl_df["Accuracy"]],
            textposition="top center",
            line=dict(color=COLORS["teal"], width=3),
            marker=dict(size=10, color=COLORS["teal"]),
        ))
        fig_tl.update_layout(
            height=300, margin=dict(l=10, r=10, t=20, b=10),
            yaxis=dict(title="Accuracy (%)", range=[60, 105]),
            plot_bgcolor="white",
        )
        st.plotly_chart(fig_tl, use_container_width=True)


# ---------------------------------------------------------------------------
# Page: Team Performance
# ---------------------------------------------------------------------------

def page_team_performance(data):
    teams = data["teams"]
    final_ml = data["final_ml"]
    name_map = get_product_name_map(teams)

    st.markdown("### Team Scorecards")
    st.caption("How well is each internal team forecasting, and how much does the system trust them?")

    tc1, tc2, tc3 = st.columns(3)
    team_cols = [
        ("Demand Planning Team", "dpt_weighted_accuracy", "dpt_weighted_bias", "dpt_weighted_forecast", tc1),
        ("Marketing Team", "mt_weighted_accuracy", "mt_weighted_bias", "mt_weighted_forecast", tc2),
        ("Statistical/ML Team", "smt_weighted_accuracy", "smt_weighted_bias", "smt_weighted_forecast", tc3),
    ]
    for tname, acc_col, bias_col, fc_col, col in team_cols:
        avg_acc = teams[acc_col].mean()
        avg_bias = teams[bias_col].mean()
        bias_dir = "↑ Over" if avg_bias > 0 else "↓ Under"
        with col:
            st.markdown(f"""<div class="kpi-card">
                <div class="label">{tname}</div>
                <div class="value">{avg_acc:.1f}%</div>
                <div class="delta {'positive' if avg_acc >= 90 else 'negative'}">
                    Avg accuracy across products
                </div>
                <div style="margin-top:0.5rem; font-size:0.85rem; color:#718096;">
                    Bias: <b>{avg_bias:+.1f}%</b> ({bias_dir})
                </div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # Team vs Machine Scatter
    st.markdown("### Team vs Machine Forecast")
    st.caption("Each dot is a product. Dots near the diagonal mean the team and machine agree.")

    scatter_data = []
    for _, row in teams.iterrows():
        pid = row["crank"]
        ml_row = final_ml[final_ml["Product"] == pid]
        ml_fc = ml_row["Final Forecast FY25 Q2"].values[0] if not ml_row.empty else 0
        best_team_fc = max(row["dpt_weighted_forecast"], row["mt_weighted_forecast"], row["smt_weighted_forecast"])
        scatter_data.append({
            "Product": name_map.get(pid, str(pid)),
            "Best Team Forecast": best_team_fc,
            "ML Forecast": ml_fc,
        })
    sdf = pd.DataFrame(scatter_data)

    fig_scatter = px.scatter(
        sdf, x="Best Team Forecast", y="ML Forecast", text="Product",
        color_discrete_sequence=[COLORS["teal"]],
    )
    max_val = max(sdf["Best Team Forecast"].max(), sdf["ML Forecast"].max()) * 1.1
    fig_scatter.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val,
                          line=dict(dash="dash", color="#aaa"))
    fig_scatter.update_traces(textposition="top center", textfont_size=9)
    fig_scatter.update_layout(
        height=450, plot_bgcolor="white",
        margin=dict(l=10, r=10, t=30, b=10),
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown("---")

    # Bias Heatmap
    st.markdown("### Bias Heatmap — Products × Teams")
    heatmap_data = []
    for _, row in teams.iterrows():
        pname = name_map.get(row["crank"], str(row["crank"]))
        heatmap_data.append({
            "Product": pname,
            "Demand Planning": row["dpt_weighted_bias"],
            "Marketing": row["mt_weighted_bias"],
            "Statistical/ML": row["smt_weighted_bias"],
        })
    hdf = pd.DataFrame(heatmap_data).set_index("Product")

    fig_hm = go.Figure(go.Heatmap(
        z=hdf.values, x=hdf.columns.tolist(), y=hdf.index.tolist(),
        colorscale="RdYlGn_r", zmid=0,
        text=[[f"{v:+.1f}%" for v in row] for row in hdf.values],
        texttemplate="%{text}", textfont=dict(size=10),
        colorbar=dict(title="Bias (%)"),
    ))
    fig_hm.update_layout(
        height=400, margin=dict(l=10, r=10, t=20, b=10),
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig_hm, use_container_width=True)

    st.markdown("---")

    # Team-only vs Blended toggle
    st.markdown("### What If We Only Used Teams?")
    show_comparison = st.toggle("Compare team-only vs. blended accuracy", value=False)
    if show_comparison:
        methods = ["Team Average\n(no correction)", "Best Single\nTeam", "ML + Raw\nTeams", "Proposed\nFramework"]
        values = [80.55, 83.12, 88.10, 90.41]
        bar_colors = [COLORS["amber"], COLORS["amber"], COLORS["teal"], COLORS["green"]]

        fig_comp = go.Figure(go.Bar(
            x=methods, y=values, marker_color=bar_colors,
            text=[f"{v:.1f}%" for v in values], textposition="outside",
        ))
        fig_comp.update_layout(
            height=350, yaxis=dict(title="Accuracy (%)", range=[70, 95]),
            plot_bgcolor="white", margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig_comp, use_container_width=True)
        st.info("Blending ML forecasts with bias-corrected team input yields **+7.3 percentage points** "
                "over the team average alone.")


# ---------------------------------------------------------------------------
# Page: Under the Hood (Model Insights)
# ---------------------------------------------------------------------------

def page_model_insights(data):
    teams = data["teams"]
    prophet = data["prophet"]
    q1 = data["q1"]
    name_map = get_product_name_map(teams)

    st.caption("This page is for technically curious users. It shows the model selection logic, "
               "accuracy heatmaps, and the equations behind the framework.")

    # Model Family Performance
    st.markdown("### Model Family Performance")
    q1_all = q1[q1["Model"].str.startswith("All_")].copy()
    q1_all["Category"] = q1_all["Model"].apply(categorize_model)
    q1_all = q1_all.dropna(subset=["Category"])

    product_class = prophet.copy()
    product_class["Group"] = product_class.apply(
        lambda r: "Seasonality-Dominant" if r["Seasonality Score"] > 0.6
        else ("Trend-Dominant" if r["Trend Score"] > 0.6 else "Mixed"), axis=1
    )
    merged = q1_all.merge(product_class[["Product", "Group"]], on="Product")
    pivot = merged.groupby(["Group", "Category"])["Accuracy (%)"].mean().unstack("Category")
    groups_order = ["Seasonality-Dominant", "Mixed", "Trend-Dominant"]
    cats_order = ["Statistical", "Tree-Based", "Regression", "Deep Learning"]
    pivot = pivot.reindex(index=groups_order, columns=cats_order)

    cat_colors = {"Statistical": COLORS["teal"], "Tree-Based": COLORS["green"],
                  "Regression": COLORS["amber"], "Deep Learning": COLORS["red"]}

    fig_ms = go.Figure()
    for cat in cats_order:
        friendly_cat = FAMILY_FRIENDLY.get(cat, cat)
        vals = pivot[cat].values if cat in pivot.columns else [0] * len(groups_order)
        fig_ms.add_trace(go.Bar(
            x=groups_order, y=vals, name=f"{friendly_cat} ({cat})",
            marker_color=cat_colors.get(cat, "#999"),
            text=[f"{v:.0f}%" if not np.isnan(v) else "" for v in vals],
            textposition="outside",
        ))
    fig_ms.update_layout(
        barmode="group", height=420,
        yaxis=dict(title="Mean Forecast Accuracy (%)", range=[40, 110]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        plot_bgcolor="white", margin=dict(l=10, r=10, t=50, b=10),
    )
    st.plotly_chart(fig_ms, use_container_width=True)

    st.markdown("---")

    # Accuracy Heatmap
    st.markdown("### Product × Model Family Accuracy")
    pivot_hm = q1_all.groupby(["Product", "Category"])["Accuracy (%)"].mean().unstack("Category")
    pivot_hm = pivot_hm.reindex(columns=cats_order)
    pivot_hm.index = pivot_hm.index.map(lambda x: name_map.get(x, str(x)))

    fig_ahm = go.Figure(go.Heatmap(
        z=pivot_hm.values, x=pivot_hm.columns.tolist(), y=pivot_hm.index.tolist(),
        colorscale="RdYlGn", zmin=40, zmax=100,
        text=[[f"{v:.0f}" if not np.isnan(v) else "" for v in row] for row in pivot_hm.values],
        texttemplate="%{text}", textfont=dict(size=10),
        colorbar=dict(title="Accuracy (%)"),
    ))
    fig_ahm.update_layout(height=400, margin=dict(l=10, r=10, t=20, b=10),
                          yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig_ahm, use_container_width=True)

    st.markdown("---")

    # Prophet Scatter
    st.markdown("### Product Temporal Characterization")
    st.caption("Products in the blue zone have strong repeating patterns. "
               "Products in the green zone are trending up or down.")

    prophet_plot = prophet.copy()
    prophet_plot["Label"] = prophet_plot["Product"].map(name_map).fillna(prophet_plot["Product"].astype(str))

    fig_ps = px.scatter(
        prophet_plot, x="Seasonality Score", y="Trend Score",
        size="R² Score", color="R² Score", text="Label",
        color_continuous_scale="RdYlGn", range_color=[0.5, 1.0],
        size_max=25,
    )
    fig_ps.add_shape(type="line", x0=0, y0=1, x1=1, y1=0, line=dict(dash="dash", color="#aaa"))
    fig_ps.add_vrect(x0=0.6, x1=1.0, fillcolor=COLORS["teal"], opacity=0.07, line_width=0)
    fig_ps.add_hrect(y0=0.6, y1=1.0, fillcolor=COLORS["green"], opacity=0.07, line_width=0)
    fig_ps.update_traces(textposition="top center", textfont_size=8)
    fig_ps.update_layout(
        height=450, plot_bgcolor="white",
        xaxis=dict(title="Seasonality Score (σ)", range=[-0.02, 1.02]),
        yaxis=dict(title="Trend Score (τ)", range=[-0.02, 1.02]),
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig_ps, use_container_width=True)

    st.markdown("---")

    # Weighting Scheme Comparison
    st.markdown("### Why Exponential Weighting?")
    schemes = ["Linear", "Quadratic", "Exponential (Proposed)"]
    acc_vals = [87.94, 89.18, 90.41]
    mape_vals = [12.06, 10.82, 9.59]

    fig_wc = make_subplots(rows=1, cols=2, subplot_titles=("Accuracy (%)", "MAPE (%)"))
    fig_wc.add_trace(go.Bar(
        x=schemes, y=acc_vals, marker_color=[COLORS["amber"], COLORS["amber"], COLORS["green"]],
        text=[f"{v:.1f}%" for v in acc_vals], textposition="outside", showlegend=False,
    ), row=1, col=1)
    fig_wc.add_trace(go.Bar(
        x=schemes, y=mape_vals, marker_color=[COLORS["red"], COLORS["red"], COLORS["teal"]],
        text=[f"{v:.1f}%" for v in mape_vals], textposition="outside", showlegend=False,
    ), row=1, col=2)
    fig_wc.update_layout(height=350, plot_bgcolor="white", margin=dict(l=10, r=10, t=40, b=10))
    fig_wc.update_yaxes(range=[0, 100], row=1, col=1)
    fig_wc.update_yaxes(range=[0, 20], row=1, col=2)
    st.plotly_chart(fig_wc, use_container_width=True)

    st.markdown("---")

    # Algorithm Walkthrough
    st.markdown("### Algorithm Walkthrough")
    with st.expander("Stage 1: Prophet-Based Exploratory Analysis"):
        st.markdown("""
For each product, we fit Facebook's **Prophet** model to decompose the sales time series into
trend and seasonal components. From these, we compute:

- **Seasonality Score (σ):** How much of the signal is periodic/repeating
- **Trend Score (τ):** How much of the signal is a long-term direction

$$\\sigma_p = \\frac{\\text{Var}(\\mathbf{s}_p)}{\\text{Var}(\\mathbf{s}_p) + \\text{Var}(\\mathbf{g}_p)}$$

Products with high seasonality get statistical models; products with strong trends get tree-based models.
""")

    with st.expander("Stage 2: Per-SKU Adaptive Model Selection"):
        st.markdown("""
Using the seasonality and trend scores, each product is assigned a **tailored subset** of models:

| Condition | Models Selected |
|---|---|
| Seasonality > 0.6 | Prophet, Holt-Winters, ARIMA |
| Trend > 0.6 | XGBoost, LightGBM, CatBoost, Random Forest |
| Both moderate | Ridge, SVR, general-purpose models |
| Sufficient data (≥8 quarters) | LSTM, GRU, TFT added |

This means each product gets its own "dream team" of models rather than one-size-fits-all.
""")

    with st.expander("Stage 3: Accuracy-Weighted Model Ensemble"):
        st.markdown("""
Each selected model is backtested on the **3 most recent quarters**. Models with accuracy below 65%
are discarded. The remaining models receive exponential weights:

$$w_{p,m,q} = \\exp\\left(\\frac{\\text{Acc}_{p,m,q}}{10}\\right)$$

The final ML forecast is the weighted average of all surviving models' bias-corrected predictions.
""")

    with st.expander("Stage 4: Team-Bias Correction"):
        st.markdown("""
Each team's historical forecasts are analyzed for systematic bias. The bias is estimated using
exponentially weighted averaging across recent quarters, then removed:

$$\\tilde{y}_{p,k}^{\\text{team}} = \\frac{f_{p,k}}{1 + \\hat{b}_{p,k}^{\\text{team}}}$$

This doesn't discard human judgment — it **calibrates** it.
""")

    with st.expander("Stage 5: Sector-Weighted Signal Fusion"):
        st.markdown("""
The ML forecast and corrected team forecast are blended with a 70/30 split, then adjusted
for sector-level trends:

$$F_p^{\\text{final}} = (0.7 \\cdot F_p^{\\text{ML}} + 0.3 \\cdot F_p^{\\text{Team}}) \\cdot (1 + \\alpha \\cdot \\delta_s)$$

Where δ_s is the year-over-year growth in the networking sector (-3% in this case)
and α = 0.5 dampens the sector signal.
""")


# ---------------------------------------------------------------------------
# Page: What-If Simulator
# ---------------------------------------------------------------------------

def _build_model_accuracy_lookup(q1):
    """Build a dict: product_id -> {model_name: {forecast, accuracy, bias}}
    using the All_ rows from the most recent quarter with actuals (Q1)."""
    lookup = {}
    all_rows = q1[q1["Model"].str.startswith("All_")].copy()
    all_rows["clean_model"] = all_rows["Model"].str.replace("All_", "", regex=False)
    for pid, grp in all_rows.groupby("Product"):
        lookup[pid] = {}
        for _, r in grp.iterrows():
            lookup[pid][r["clean_model"]] = {
                "forecast": r.get("Forecast FY25 Q1", 0),
                "accuracy": r.get("Accuracy (%)", 0),
                "bias": r.get("Bias (%)", 0),
            }
    return lookup


def _accuracy_badge(acc):
    if acc >= 95:
        bg, fg = "#C6F6D5", "#22543D"
    elif acc >= 85:
        bg, fg = "#BEE3F8", "#2A4365"
    elif acc >= 70:
        bg, fg = "#FEFCBF", "#744210"
    else:
        bg, fg = "#FED7D7", "#742A2A"
    return (f'<span style="background:{bg};color:{fg};padding:2px 8px;'
            f'border-radius:10px;font-size:0.78rem;font-weight:600;">'
            f'{acc:.1f}%</span>')


def page_what_if(data):
    teams = data["teams"]
    final_ml = data["final_ml"]
    final_weighted = data["final_weighted"]
    q1 = data["q1"]
    name_map = get_product_name_map(teams)
    model_lookup = _build_model_accuracy_lookup(q1)

    st.caption("Explore scenarios by adjusting the blend between ML and team forecasts, "
               "swap individual ML models per product, change the sector outlook, "
               "or exclude products from the portfolio.")

    # ------------------------------------------------------------------
    # Section 1: ML / Team Weight Slider
    # ------------------------------------------------------------------
    st.markdown("### ML / Team Weight Balance")
    ml_weight = st.slider(
        "Machine Learning Weight (%)", min_value=0, max_value=100, value=70,
        help="70% ML / 30% Team is the default. Drag to explore alternatives.",
    )
    team_weight = 100 - ml_weight

    fig_split = go.Figure()
    fig_split.add_trace(go.Bar(
        x=[ml_weight], y=["Blend"], orientation="h", name="ML Forecast",
        marker_color=COLORS["teal"], text=[f"ML {ml_weight}%"], textposition="inside",
        textfont=dict(color="white", size=13),
    ))
    fig_split.add_trace(go.Bar(
        x=[team_weight], y=["Blend"], orientation="h", name="Team Forecast",
        marker_color=COLORS["green"], text=[f"Team {team_weight}%"], textposition="inside",
        textfont=dict(color="white", size=13),
    ))
    fig_split.update_layout(
        barmode="stack", height=70, margin=dict(l=0, r=0, t=0, b=0),
        xaxis=dict(visible=False), yaxis=dict(visible=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5),
        plot_bgcolor="white",
    )
    st.plotly_chart(fig_split, use_container_width=True)

    # ------------------------------------------------------------------
    # Section 2: Per-team weight sliders
    # ------------------------------------------------------------------
    st.markdown("### Team Weight Breakdown")
    st.caption(f"The **{team_weight}%** team allocation is split among three internal teams. "
               "Adjust individual team influence below.")

    tw1, tw2, tw3 = st.columns(3)
    with tw1:
        dpt_w = st.slider("Demand Planning Team", min_value=0, max_value=100, value=34,
                           key="dpt_w", help="Default: ~33%")
    with tw2:
        mt_w = st.slider("Marketing Team", min_value=0, max_value=100, value=33,
                          key="mt_w", help="Default: ~33%")
    with tw3:
        smt_w = st.slider("Statistical/ML Team", min_value=0, max_value=100, value=33,
                           key="smt_w", help="Default: ~33%")

    raw_team_total = dpt_w + mt_w + smt_w
    if raw_team_total > 0:
        dpt_pct = dpt_w / raw_team_total
        mt_pct = mt_w / raw_team_total
        smt_pct = smt_w / raw_team_total
    else:
        dpt_pct = mt_pct = smt_pct = 1 / 3

    team_breakdown_cols = st.columns(3)
    team_labels = [
        ("Demand Planning", dpt_pct, COLORS["teal"]),
        ("Marketing", mt_pct, COLORS["amber"]),
        ("Statistical/ML", smt_pct, COLORS["green"]),
    ]
    for col, (tname, pct, color) in zip(team_breakdown_cols, team_labels):
        effective_pct = pct * team_weight
        with col:
            st.markdown(
                f"<div style='text-align:center; padding:0.4rem; border-radius:8px; "
                f"border:2px solid {color};'>"
                f"<span style='font-size:0.8rem; color:#718096;'>{tname}</span><br>"
                f"<span style='font-size:1.4rem; font-weight:700; color:{color};'>"
                f"{pct:.0%}</span>"
                f"<span style='font-size:0.75rem; color:#A0AEC0;'> of team</span><br>"
                f"<span style='font-size:0.7rem; color:#A0AEC0;'>"
                f"= {effective_pct:.1f}% of total forecast</span>"
                f"</div>", unsafe_allow_html=True)

    st.markdown("---")

    # ------------------------------------------------------------------
    # Section 3: Per-Product ML Model Selection
    # ------------------------------------------------------------------
    st.markdown("### ML Model Selection per Product")
    st.caption("Choose which ML model drives the forecast for each product. "
               "The accuracy badge shows that model's historical performance "
               "on FY25 Q1 (the most recent quarter with actuals).")

    ENSEMBLE_LABEL = "Weighted Ensemble (default)"
    all_products = sorted(teams["crank"].unique())
    model_choices = {}

    for pid in all_products:
        pname = name_map.get(pid, str(pid))
        product_models = model_lookup.get(pid, {})
        if not product_models:
            continue

        sorted_models = sorted(product_models.items(),
                               key=lambda kv: kv[1]["accuracy"], reverse=True)

        option_labels = [ENSEMBLE_LABEL]
        option_map = {ENSEMBLE_LABEL: None}
        for mname, stats in sorted_models:
            friendly = friendly_model_name(mname)
            label = f"{friendly}  —  {stats['accuracy']:.1f}% acc  |  {stats['bias']:+.1f}% bias"
            option_labels.append(label)
            option_map[label] = mname

        with st.expander(f"**{pname}** — {len(sorted_models)} models available", expanded=False):
            top3 = sorted_models[:3]
            badge_html = " &nbsp; ".join(
                f"<span style='font-size:0.8rem;color:#4A5568;'>"
                f"{friendly_model_name(m)}</span> {_accuracy_badge(s['accuracy'])}"
                for m, s in top3
            )
            st.markdown(f"**Top models:** {badge_html}", unsafe_allow_html=True)

            chosen = st.selectbox(
                f"ML model for {pname}",
                options=option_labels,
                index=0,
                key=f"model_sel_{pid}",
                label_visibility="collapsed",
            )
            model_choices[pid] = option_map[chosen]

            if model_choices[pid] is not None:
                sel = product_models[model_choices[pid]]
                family = MODEL_FAMILIES.get(model_choices[pid], "—")
                friendly_fam = FAMILY_FRIENDLY.get(family, family)
                st.markdown(
                    f"<div style='padding:0.5rem 1rem;background:#EBF8FF;"
                    f"border-radius:8px;margin-top:0.3rem;'>"
                    f"<b>Selected:</b> {friendly_model_name(model_choices[pid])} "
                    f"&nbsp;|&nbsp; Family: <i>{friendly_fam}</i> "
                    f"&nbsp;|&nbsp; Q1 Accuracy: {_accuracy_badge(sel['accuracy'])} "
                    f"&nbsp;|&nbsp; Bias: <code>{sel['bias']:+.1f}%</code>"
                    f"</div>", unsafe_allow_html=True)
            else:
                st.info("Using the weighted ensemble of all models (default pipeline).")

    st.markdown("---")

    # ------------------------------------------------------------------
    # Section 4: Sector Adjustment Override
    # ------------------------------------------------------------------
    st.markdown("### Sector Growth Scenario")
    sector_delta = st.select_slider(
        "Sector year-over-year growth",
        options=[-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5],
        value=-3,
        format_func=lambda x: f"{x:+d}%",
    )
    alpha = 0.5

    # ------------------------------------------------------------------
    # Section 5: Product Exclusion
    # ------------------------------------------------------------------
    st.markdown("### Product Exclusion")
    all_names = [name_map.get(p, str(p)) for p in all_products]
    excluded_names = st.multiselect("Exclude products from portfolio", all_names, default=[])
    excluded_ids = [pid for pid, nm in name_map.items() if nm in excluded_names]

    st.markdown("---")

    # ------------------------------------------------------------------
    # Section 6: Compute & Display Results
    # ------------------------------------------------------------------
    st.markdown("### Simulated Portfolio Results")

    results = []
    for _, row in teams.iterrows():
        pid = row["crank"]
        if pid in excluded_ids:
            continue
        pname = name_map.get(pid, str(pid))

        chosen_model = model_choices.get(pid)
        product_models = model_lookup.get(pid, {})

        if chosen_model and chosen_model in product_models:
            ml_fc = product_models[chosen_model]["forecast"]
            model_acc = product_models[chosen_model]["accuracy"]
            model_label = friendly_model_name(chosen_model)
        else:
            ml_row = final_ml[final_ml["Product"] == pid]
            ml_fc = ml_row["Final Forecast FY25 Q2"].values[0] if not ml_row.empty else 0
            if product_models:
                accs = [v["accuracy"] for v in product_models.values()]
                model_acc = np.mean(accs)
            else:
                model_acc = 0
            model_label = "Ensemble"

        team_fc = (dpt_pct * row["dpt_weighted_forecast"] +
                   mt_pct * row["mt_weighted_forecast"] +
                   smt_pct * row["smt_weighted_forecast"])

        blended = (ml_weight / 100) * ml_fc + (team_weight / 100) * team_fc
        adjusted = blended * (1 + alpha * sector_delta / 100)

        fw_row = final_weighted[final_weighted["Product"] == pid]
        original = fw_row["Final Weighted Forecast"].values[0] if not fw_row.empty else 0

        results.append({
            "Product": pname,
            "ML Model": model_label,
            "Model Accuracy": model_acc,
            "Original Forecast": original,
            "Scenario Forecast": adjusted,
            "Change (%)": ((adjusted - original) / max(original, 1)) * 100,
            "ML Component": (ml_weight / 100) * ml_fc,
            "DPT Component": (team_weight / 100) * dpt_pct * row["dpt_weighted_forecast"],
            "MT Component": (team_weight / 100) * mt_pct * row["mt_weighted_forecast"],
            "SMT Component": (team_weight / 100) * smt_pct * row["smt_weighted_forecast"],
        })

    rdf = pd.DataFrame(results)

    if not rdf.empty:
        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            total_orig = rdf["Original Forecast"].sum()
            total_new = rdf["Scenario Forecast"].sum()
            change = ((total_new - total_orig) / max(total_orig, 1)) * 100
            st.markdown(kpi_card("Portfolio Forecast",
                                  f"{total_new:,.0f}",
                                  f"{change:+.1f}% vs original",
                                  "positive" if change >= 0 else "negative"),
                        unsafe_allow_html=True)
        with mc2:
            st.markdown(kpi_card("Products Included",
                                  f"{len(rdf)} / {len(teams)}",
                                  f"{len(excluded_ids)} excluded", "positive"),
                        unsafe_allow_html=True)
        with mc3:
            avg_acc = rdf["Model Accuracy"].mean()
            st.markdown(kpi_card("Avg Model Accuracy",
                                  f"{avg_acc:.1f}%",
                                  "across selected models",
                                  "positive" if avg_acc >= 85 else "negative"),
                        unsafe_allow_html=True)

        st.markdown("")

        # Model accuracy per product — horizontal bar with color-coded accuracy
        st.markdown("#### Model Performance per Product")
        fig_acc = go.Figure()
        acc_colors = [
            COLORS["green"] if a >= 95 else
            COLORS["teal"] if a >= 85 else
            COLORS["amber"] if a >= 70 else
            COLORS["red"]
            for a in rdf["Model Accuracy"]
        ]
        fig_acc.add_trace(go.Bar(
            y=rdf["Product"], x=rdf["Model Accuracy"], orientation="h",
            marker_color=acc_colors,
            text=[f'{row["ML Model"]}  {row["Model Accuracy"]:.1f}%'
                  for _, row in rdf.iterrows()],
            textposition="inside",
            textfont=dict(color="white", size=11),
        ))
        fig_acc.add_vline(x=90, line_dash="dash", line_color="#A0AEC0",
                          annotation_text="Framework target (90%)",
                          annotation_position="top right")
        fig_acc.update_layout(
            height=max(300, len(rdf) * 45),
            margin=dict(l=10, r=10, t=30, b=10),
            xaxis=dict(title="Accuracy (%)", range=[0, 105]),
            yaxis=dict(autorange="reversed"),
            plot_bgcolor="white", showlegend=False,
        )
        st.plotly_chart(fig_acc, use_container_width=True)

        # Stacked bar showing component breakdown per product
        st.markdown("#### Forecast Component Breakdown")
        fig_wi = go.Figure()
        fig_wi.add_trace(go.Bar(
            y=rdf["Product"], x=rdf["ML Component"],
            name="ML Forecast", orientation="h", marker_color=COLORS["teal"],
        ))
        fig_wi.add_trace(go.Bar(
            y=rdf["Product"], x=rdf["DPT Component"],
            name="Demand Planning", orientation="h", marker_color=COLORS["deep_blue"],
        ))
        fig_wi.add_trace(go.Bar(
            y=rdf["Product"], x=rdf["MT Component"],
            name="Marketing", orientation="h", marker_color=COLORS["amber"],
        ))
        fig_wi.add_trace(go.Bar(
            y=rdf["Product"], x=rdf["SMT Component"],
            name="Statistical/ML", orientation="h", marker_color=COLORS["green"],
        ))
        fig_wi.update_layout(
            barmode="stack", height=420, margin=dict(l=10, r=10, t=30, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            xaxis_title="Units (stacked by source)", yaxis=dict(autorange="reversed"),
            plot_bgcolor="white",
        )
        st.plotly_chart(fig_wi, use_container_width=True)

        # Side-by-side comparison
        st.markdown("#### Original vs Scenario")
        fig_comp = go.Figure()
        fig_comp.add_trace(go.Bar(
            y=rdf["Product"], x=rdf["Original Forecast"],
            name="Original", orientation="h", marker_color=COLORS["dark_gray"],
        ))
        fig_comp.add_trace(go.Bar(
            y=rdf["Product"], x=rdf["Scenario Forecast"],
            name="Scenario", orientation="h", marker_color=COLORS["teal"],
        ))
        fig_comp.update_layout(
            barmode="group", height=400, margin=dict(l=10, r=10, t=30, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis_title="Units", yaxis=dict(autorange="reversed"),
            plot_bgcolor="white",
        )
        st.plotly_chart(fig_comp, use_container_width=True)

        with st.expander("View detailed numbers"):
            detail_df = rdf[["Product", "ML Model", "Model Accuracy",
                             "Original Forecast", "Scenario Forecast", "Change (%)",
                             "ML Component", "DPT Component", "MT Component", "SMT Component"]]
            st.dataframe(detail_df.style.format({
                "Model Accuracy": "{:.1f}%",
                "Original Forecast": "{:,.0f}",
                "Scenario Forecast": "{:,.0f}",
                "Change (%)": "{:+.1f}%",
                "ML Component": "{:,.0f}",
                "DPT Component": "{:,.0f}",
                "MT Component": "{:,.0f}",
                "SMT Component": "{:,.0f}",
            }), use_container_width=True)
    else:
        st.warning("All products excluded — nothing to show.")


# ---------------------------------------------------------------------------
# Entry / Landing Screen
# ---------------------------------------------------------------------------

def entry_screen():
    st.markdown("""
    <div style="text-align:center; padding: 2rem 0;">
        <h1 style="color:#1A365D; font-size:2.5rem; margin-bottom:0.3rem;">
            Adaptive Forecast Platform
        </h1>
        <p style="color:#718096; font-size:1.1rem; max-width:600px; margin:0 auto;">
            3-layer forecasting framework that blends machine learning, human judgment,
            and market signals into one trustworthy number per product.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    col_upload, col_or, col_preload = st.columns([4, 1, 4])

    with col_upload:
        st.markdown("#### Upload Your Data")
        uploaded = st.file_uploader("Upload a CSV file with historical sales data",
                                     type=["csv"], key="csv_upload")
        if st.button("Generate Forecast", type="primary", use_container_width=True):
            if uploaded is not None:
                st.session_state["pipeline_state"] = "completed"
                st.session_state["data_loaded"] = True
                st.rerun()
            else:
                st.session_state["pipeline_state"] = "running"
                st.session_state["data_loaded"] = True
                st.rerun()

    with col_or:
        st.markdown("<div style='text-align:center; padding-top:4rem; color:#A0AEC0; "
                    "font-weight:600; font-size:1.1rem;'>OR</div>", unsafe_allow_html=True)

    with col_preload:
        st.markdown("#### Use Preloaded Data")
        st.markdown("Load the built-in dataset of **10 networking products** across "
                    "**multiple fiscal quarters** with team forecasts and ML model results.")
        if st.button("Ingest Preloaded Data", type="secondary", use_container_width=True):
            st.session_state["pipeline_state"] = "completed"
            st.session_state["data_loaded"] = True
            st.rerun()

    st.markdown("---")

    st.markdown("""
    <div style="text-align:center; padding:1rem 0;">
        <p style="color:#A0AEC0; font-size:0.85rem;">
            Built with Streamlit — plugs into Snowflake, no IT permissions needed.<br>
            20 models · 4 families · 3 team inputs · sector-level calibration
        </p>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Chatbot — OpenRouter-powered assistant
# ---------------------------------------------------------------------------

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_API_KEY = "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"

def _build_system_prompt(data):
    """Construct a rich system prompt so the LLM understands the platform."""
    context_parts = [
        "You are the Forecast Assistant embedded in the Adaptive Forecast Platform dashboard.",
        "This platform uses a 3-layer adaptive forecasting framework for Cisco product demand:",
        "  Layer 1 — Per-SKU model selection (Prophet EDA scores seasonality & trend, then picks from 20 models across 4 families: Statistical, Tree-Based, Regression, Deep Learning).",
        "  Layer 2 — Team bias correction (Demand Planning, Marketing, Statistical/ML teams' forecasts are corrected using exponentially-weighted historical bias).",
        "  Layer 3 — Sector-weighted signal fusion (ML ensemble + corrected team forecasts blended 70/30, then calibrated with sector growth data).",
        "",
        "Key results: overall accuracy 90.41%, bias +0.73%, across 10 networking products.",
        "Model families: Statistical (Prophet, Holt-Winters, ARIMA, SARIMA, VAR), "
        "Tree-Based (XGBoost, LightGBM, CatBoost, RandomForest, GradientBoosting, ExtraTrees, HGBR), "
        "Regression (SVR, Ridge, Lasso, BayesianRidge), "
        "Deep Learning (LSTM, GRU, CNN-1D, TFT — a lightweight Transformer Encoder).",
    ]

    if data is not None:
        teams = data.get("teams")
        if teams is not None:
            name_map = dict(zip(teams["crank"], teams["pname"]))
            products = ", ".join(f"{pid}: {nm}" for pid, nm in sorted(name_map.items()))
            context_parts.append(f"\nProducts in the portfolio: {products}")

            for _, row in teams.iterrows():
                pid = row["crank"]
                pname = name_map.get(pid, str(pid))
                context_parts.append(
                    f"  {pname} — DPT accuracy: {row['dpt_weighted_accuracy']:.1f}%, "
                    f"MT accuracy: {row['mt_weighted_accuracy']:.1f}%, "
                    f"SMT accuracy: {row['smt_weighted_accuracy']:.1f}%, "
                    f"lifecycle: {row.get('plifecycle', 'N/A')}"
                )

        final_weighted = data.get("final_weighted")
        if final_weighted is not None:
            context_parts.append("\nFinal weighted forecasts for FY25 Q2:")
            for _, row in final_weighted.iterrows():
                pid = row["Product"]
                pname = name_map.get(pid, str(pid)) if teams is not None else str(pid)
                context_parts.append(f"  {pname}: {row['Final Weighted Forecast']:,.0f} units")

        q1 = data.get("q1")
        if q1 is not None:
            q1_all = q1[q1["Model"].str.startswith("All_")]
            best_per = q1_all.groupby("Product").apply(
                lambda g: g.loc[g["Accuracy (%)"].idxmax()]
            ).reset_index(drop=True)
            context_parts.append("\nBest model per product (FY25 Q1):")
            for _, row in best_per.iterrows():
                pid = row["Product"]
                pname = name_map.get(pid, str(pid)) if teams is not None else str(pid)
                context_parts.append(
                    f"  {pname}: {row['Model'].replace('All_', '')} — "
                    f"accuracy {row['Accuracy (%)']:.1f}%, bias {row['Bias (%)']:+.1f}%"
                )

        prophet = data.get("prophet")
        if prophet is not None:
            context_parts.append("\nProphet pattern analysis:")
            for _, row in prophet.iterrows():
                context_parts.append(
                    f"  {row['Product']}: seasonality={row['Seasonality Score']:.2f}, "
                    f"trend={row['Trend Score']:.2f}, R²={row['R² Score']:.2f}"
                )

    context_parts.extend([
        "",
        "Dashboard pages: Command Center (portfolio KPIs & traffic lights), "
        "Product Drilldown (per-product deep dive), Team Performance (team bias scorecards), "
        "Under the Hood (model selection logic & accuracy heatmaps), "
        "What-If Simulator (adjust ML/team weights, swap models, sector scenarios).",
        "",
        "Instructions:",
        "- Answer concisely and helpfully about forecasts, model performance, product insights, and methodology.",
        "- Use specific numbers from the data when possible.",
        "- If the user asks about a product, reference its name, lifecycle stage, and relevant forecast numbers.",
        "- If the user asks about a model, explain which family it belongs to and its accuracy.",
        "- Keep answers under 200 words unless the user asks for detail.",
        "- Be friendly and professional. Use plain language, avoid raw ML jargon unless asked.",
        "- IMPORTANT — Source citation rule: When your answer includes information that comes from "
        "outside the dashboard data (e.g. general best practices, industry benchmarks, improvement "
        "suggestions, profit/loss insights, supply chain advice, or any external knowledge), "
        "you MUST add 1–2 brief source references at the very end of your answer in this format:\n"
        "  📎 Sources:\n"
        "  - [Short title](URL)\n"
        "  - [Short title](URL)\n"
        "Pick credible sources like research papers, official docs, or well-known industry sites "
        "(e.g. McKinsey, Gartner, IEEE, scikit-learn docs, TensorFlow docs, Hyndman's forecasting textbook). "
        "If the answer is based purely on the dashboard's own data, do NOT add sources.",
    ])
    return "\n".join(context_parts)


def _chat_completion(messages, api_key):
    """Call OpenRouter chat completions API."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://adaptive-forecast-platform.streamlit.app",
        "X-Title": "Adaptive Forecast Platform",
    }
    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "max_tokens": 600,
        "temperature": 0.5,
    }
    try:
        resp = requests.post(OPENROUTER_API_URL, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"Sorry, I couldn't get a response. Error: {str(e)}"


def render_chatbot(data):
    """Render a floating chatbot widget at the bottom-right of the page.

    Uses a fixed-position FAB (bot icon) that opens an inline chat panel.
    All chat state lives in st.session_state so it persists across pages.
    """

    if "chat_open" not in st.session_state:
        st.session_state["chat_open"] = False
    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []
    if "chat_processing" not in st.session_state:
        st.session_state["chat_processing"] = False

    # ---- Inject chatbot-specific CSS ----
    st.markdown("""
    <style>
    /* Chat container */
    .chat-conversation {
        display: flex; flex-direction: column; gap: 0.5rem;
        padding: 0.5rem 0.2rem;
    }

    /* Shared bubble base */
    .chat-row { display: flex; align-items: flex-end; gap: 0.45rem; }
    .chat-row-bot { justify-content: flex-start; }
    .chat-row-user { justify-content: flex-end; }

    .chat-avatar {
        width: 28px; height: 28px; border-radius: 50%;
        display: flex; align-items: center; justify-content: center;
        font-size: 0.9rem; flex-shrink: 0;
    }
    .chat-avatar-bot { background: #2B6CB0; }
    .chat-avatar-user { background: #718096; }

    .chat-bubble {
        max-width: 80%; padding: 0.6rem 0.9rem;
        font-size: 0.87rem; line-height: 1.55;
        word-wrap: break-word; white-space: pre-wrap;
    }
    .chat-bubble a { color: inherit; text-decoration: underline; }
    .chat-bubble-bot {
        background: #EBF8FF; color: #1A365D;
        border-radius: 16px 16px 16px 4px;
        border: 1px solid #BEE3F8;
    }
    .chat-bubble-user {
        background: linear-gradient(135deg, #2B6CB0, #1A365D); color: white;
        border-radius: 16px 16px 4px 16px;
    }

    /* Typing indicator */
    .chat-bubble-typing {
        background: #EBF8FF; color: #A0AEC0;
        border-radius: 16px 16px 16px 4px; border: 1px solid #BEE3F8;
        padding: 0.6rem 0.9rem; font-style: italic; font-size: 0.85rem;
    }

    /* Header */
    .cb-header {
        background: linear-gradient(135deg, #2B6CB0, #1A365D);
        color: white; padding: 0.7rem 1rem; border-radius: 12px;
        margin-bottom: 0.7rem; display: flex; align-items: center; gap: 0.5rem;
        font-weight: 600;
    }
    .cb-header-icon {
        width: 30px; height: 30px; background: rgba(255,255,255,0.2);
        border-radius: 50%; display: flex; align-items: center;
        justify-content: center; font-size: 1.1rem;
    }
    </style>
    """, unsafe_allow_html=True)

    # ---- FAB button (always shown at bottom when chat is closed) ----
    if not st.session_state["chat_open"]:
        with st.container():
            if st.button("🤖 Ask Forecast Assistant", key="fab_open_chat",
                         type="primary", use_container_width=False):
                st.session_state["chat_open"] = True
                if not st.session_state["chat_messages"]:
                    st.session_state["chat_messages"].append({
                        "role": "assistant",
                        "content": ("Hi! I'm your Forecast Assistant. Ask me anything "
                                    "about product forecasts, model performance, team "
                                    "biases, or how the pipeline works.")
                    })
                st.rerun()

        st.markdown("""
        <style>
        /* Style the open-chat button as a fixed FAB */
        button[data-testid="stBaseButton-primary"]:has(p:is(:last-child)) {
            position: fixed !important;
            bottom: 28px !important;
            right: 28px !important;
            border-radius: 28px !important;
            background: linear-gradient(135deg, #2B6CB0, #1A365D) !important;
            color: white !important;
            box-shadow: 0 4px 16px rgba(26,54,93,0.35) !important;
            z-index: 99999 !important;
            font-size: 0.9rem !important;
            padding: 0.5rem 1.2rem !important;
            width: auto !important;
            min-width: 0 !important;
        }
        </style>
        """, unsafe_allow_html=True)
        return

    # ---- Chat panel (open state) ----
    st.markdown("---")
    st.markdown(
        '<div class="cb-header">'
        '<div class="cb-header-icon">🤖</div>'
        'Forecast Assistant'
        '</div>',
        unsafe_allow_html=True,
    )

    # Render conversation as WhatsApp-style HTML bubbles
    def _escape(text):
        return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                .replace("\n", "<br>"))

    bubbles_html = '<div class="chat-conversation">'
    for msg in st.session_state["chat_messages"]:
        content = _escape(msg["content"])
        if msg["role"] == "assistant":
            bubbles_html += (
                '<div class="chat-row chat-row-bot">'
                '<div class="chat-avatar chat-avatar-bot">🤖</div>'
                f'<div class="chat-bubble chat-bubble-bot">{content}</div>'
                '</div>'
            )
        else:
            bubbles_html += (
                '<div class="chat-row chat-row-user">'
                f'<div class="chat-bubble chat-bubble-user">{content}</div>'
                '<div class="chat-avatar chat-avatar-user">👤</div>'
                '</div>'
            )

    if st.session_state["chat_processing"]:
        bubbles_html += (
            '<div class="chat-row chat-row-bot">'
            '<div class="chat-avatar chat-avatar-bot">🤖</div>'
            '<div class="chat-bubble chat-bubble-typing">Thinking...</div>'
            '</div>'
        )
    bubbles_html += '</div>'

    chat_area = st.container(height=400)
    with chat_area:
        st.markdown(bubbles_html, unsafe_allow_html=True)

    # Chat input
    user_input = st.chat_input("Ask about forecasts, models, products...",
                               key="chat_user_input")
    if user_input and not st.session_state["chat_processing"]:
        st.session_state["chat_messages"].append(
            {"role": "user", "content": user_input}
        )
        st.session_state["chat_processing"] = True
        st.rerun()

    if st.session_state["chat_processing"]:
        system_prompt = _build_system_prompt(data)
        api_messages = [{"role": "system", "content": system_prompt}]
        for msg in st.session_state["chat_messages"][-20:]:
            api_messages.append({"role": msg["role"], "content": msg["content"]})

        reply = _chat_completion(api_messages, OPENROUTER_API_KEY)
        st.session_state["chat_messages"].append(
            {"role": "assistant", "content": reply}
        )
        st.session_state["chat_processing"] = False
        st.rerun()

    # Close / minimize button
    close_col, clear_col, _ = st.columns([1, 1, 3])
    with close_col:
        if st.button("▼ Minimize", key="chat_minimize"):
            st.session_state["chat_open"] = False
            st.rerun()
    with clear_col:
        if st.button("🗑 Clear Chat", key="chat_clear"):
            st.session_state["chat_messages"] = [{
                "role": "assistant",
                "content": ("Chat cleared. Ask me anything about forecasts, "
                            "models, or the pipeline!")
            }]
            st.rerun()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(
        layout="wide",
        page_title="Adaptive Forecast Platform",
        page_icon="📊",
        initial_sidebar_state="collapsed",
    )
    inject_css()

    if "pipeline_state" not in st.session_state:
        st.session_state["pipeline_state"] = "idle"
    if "data_loaded" not in st.session_state:
        st.session_state["data_loaded"] = False
    if "selected_product" not in st.session_state:
        st.session_state["selected_product"] = 1

    if st.session_state["pipeline_state"] == "idle":
        entry_screen()
        return

    data = load_all_data()

    if st.session_state["pipeline_state"] == "running":
        run_pipeline_simulation(data)
        st.session_state["pipeline_state"] = "completed"
        st.rerun()

    st.sidebar.markdown("## 📊 Forecast Platform")
    st.sidebar.markdown("---")
    page = st.sidebar.radio(
        "Navigate",
        ["Command Center", "Product Drilldown", "Team Performance",
         "Under the Hood", "What-If Simulator"],
        index=0,
    )
    st.sidebar.markdown("---")
    if st.sidebar.button("Reset / New Session"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

    st.sidebar.markdown("""
    <div style="padding-top:1rem; font-size:0.75rem; color:#A0AEC0;">
        Accuracy: <b>90.41%</b><br>
        Bias: <b>+0.73%</b><br>
        Products: <b>10</b><br>
        Models: <b>20</b>
    </div>
    """, unsafe_allow_html=True)

    if page == "Command Center":
        st.title("Command Center")
        page_command_center(data)
    elif page == "Product Drilldown":
        st.title("Product Drilldown")
        page_product_drilldown(data)
    elif page == "Team Performance":
        st.title("Team Performance")
        page_team_performance(data)
    elif page == "Under the Hood":
        st.title("Under the Hood")
        page_model_insights(data)
    elif page == "What-If Simulator":
        st.title("What-If Simulator")
        page_what_if(data)

    render_chatbot(data)


if __name__ == "__main__":
    main()
