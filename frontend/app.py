import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st


BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"


def _resolve_api_url() -> str:
    env_url = os.getenv("API_URL")
    if env_url:
        return env_url
    try:
        return st.secrets.get("API_URL", "http://localhost:8000")
    except Exception:
        return "http://localhost:8000"


API_URL = _resolve_api_url()

st.set_page_config(
    page_title="HealthAI — Risk Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global Styles ──────────────────────────────────────────────────────────────
st.markdown(
    """
    <link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&display=swap" rel="stylesheet">

    <style>
    /* ── Base ── */
    :root {
        --bg:        #080c14;
        --surface:   #0d1422;
        --surface2:  #111927;
        --border:    #1e2d45;
        --accent:    #00e5ff;
        --accent2:   #7b5ea7;
        --red:       #ff4d6d;
        --amber:     #ffb703;
        --green:     #06d6a0;
        --text:      #e8edf5;
        --muted:     #5a7080;
        --font-head: 'Syne', sans-serif;
        --font-mono: 'DM Mono', monospace;
        --font-body: 'DM Sans', sans-serif;
    }

    html, body, [data-testid="stAppViewContainer"] {
        background: var(--bg) !important;
        color: var(--text) !important;
        font-family: var(--font-body) !important;
    }

    [data-testid="stSidebar"] {
        background: var(--surface) !important;
        border-right: 1px solid var(--border) !important;
    }

    /* ── Hide Streamlit chrome ── */
    #MainMenu, footer, header { visibility: hidden; }
    [data-testid="stToolbar"] { display: none; }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 4px; }
    ::-webkit-scrollbar-track { background: var(--bg); }
    ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 2px; }

    /* ── Typography ── */
    h1, h2, h3, .syne { font-family: var(--font-head) !important; }

    /* ── Metric cards ── */
    [data-testid="stMetric"] {
        background: var(--surface2) !important;
        border: 1px solid var(--border) !important;
        border-radius: 12px !important;
        padding: 20px 24px !important;
        position: relative;
        overflow: hidden;
    }
    [data-testid="stMetric"]::before {
        content: '';
        position: absolute;
        top: 0; left: 0;
        width: 3px; height: 100%;
        background: var(--accent);
        border-radius: 12px 0 0 12px;
    }
    [data-testid="stMetricLabel"] {
        font-family: var(--font-mono) !important;
        font-size: 11px !important;
        letter-spacing: 0.12em !important;
        text-transform: uppercase !important;
        color: var(--muted) !important;
    }
    [data-testid="stMetricValue"] {
        font-family: var(--font-head) !important;
        font-size: 28px !important;
        font-weight: 700 !important;
        color: var(--accent) !important;
    }

    /* ── Form inputs ── */
    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input {
        background: var(--surface2) !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
        color: var(--text) !important;
        font-family: var(--font-mono) !important;
        font-size: 14px !important;
        padding: 10px 14px !important;
        transition: border-color 0.2s ease;
    }
    [data-testid="stNumberInput"] input:focus,
    [data-testid="stTextInput"] input:focus {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 2px rgba(0, 229, 255, 0.12) !important;
        outline: none !important;
    }
    [data-testid="stNumberInput"] label,
    [data-testid="stTextInput"] label {
        font-family: var(--font-mono) !important;
        font-size: 11px !important;
        letter-spacing: 0.1em !important;
        text-transform: uppercase !important;
        color: var(--muted) !important;
    }

    /* ── Submit button ── */
    [data-testid="stFormSubmitButton"] button {
        background: linear-gradient(135deg, var(--accent) 0%, #0099bb 100%) !important;
        color: #080c14 !important;
        font-family: var(--font-head) !important;
        font-weight: 700 !important;
        font-size: 14px !important;
        letter-spacing: 0.08em !important;
        text-transform: uppercase !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 14px 36px !important;
        cursor: pointer !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 0 24px rgba(0, 229, 255, 0.25) !important;
        width: 100% !important;
    }
    [data-testid="stFormSubmitButton"] button:hover {
        box-shadow: 0 0 40px rgba(0, 229, 255, 0.45) !important;
        transform: translateY(-1px) !important;
    }

    /* ── Alerts ── */
    [data-testid="stSuccess"] {
        background: rgba(6, 214, 160, 0.08) !important;
        border: 1px solid var(--green) !important;
        border-radius: 10px !important;
        color: var(--green) !important;
        font-family: var(--font-mono) !important;
    }
    [data-testid="stWarning"] {
        background: rgba(255, 183, 3, 0.08) !important;
        border: 1px solid var(--amber) !important;
        border-radius: 10px !important;
        color: var(--amber) !important;
    }
    [data-testid="stError"] {
        background: rgba(255, 77, 109, 0.08) !important;
        border: 1px solid var(--red) !important;
        border-radius: 10px !important;
        color: var(--red) !important;
    }
    [data-testid="stInfo"] {
        background: rgba(0, 229, 255, 0.06) !important;
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
        color: var(--muted) !important;
    }

    /* ── Progress bar ── */
    [data-testid="stProgress"] > div > div {
        background: linear-gradient(90deg, var(--green), var(--accent)) !important;
        border-radius: 4px !important;
    }
    [data-testid="stProgress"] > div {
        background: var(--surface2) !important;
        border-radius: 4px !important;
        height: 8px !important;
    }

    /* ── Plotly chart containers ── */
    [data-testid="stPlotlyChart"] {
        background: var(--surface2) !important;
        border: 1px solid var(--border) !important;
        border-radius: 14px !important;
        padding: 8px !important;
    }

    /* ── Divider ── */
    hr {
        border-color: var(--border) !important;
        margin: 2rem 0 !important;
    }

    /* ── Sidebar elements ── */
    [data-testid="stSidebar"] label {
        font-family: var(--font-mono) !important;
        font-size: 11px !important;
        text-transform: uppercase !important;
        letter-spacing: 0.1em !important;
        color: var(--muted) !important;
    }

    /* ── Column containers ── */
    [data-testid="column"] {
        padding: 0 8px !important;
    }

    /* ── Number input spinners ── */
    [data-testid="stNumberInput"] button {
        background: var(--border) !important;
        color: var(--accent) !important;
        border: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 8px 0 24px;">
            <div style="font-family:'Syne',sans-serif; font-size:22px; font-weight:800;
                        color:#00e5ff; letter-spacing:-0.02em;">
                HealthAI
            </div>
            <div style="font-family:'DM Mono',monospace; font-size:10px;
                        color:#5a7080; letter-spacing:0.15em; text-transform:uppercase;
                        margin-top:2px;">
                Risk Intelligence v2
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        "<div style='font-family:\"DM Mono\",monospace; font-size:10px; "
        "color:#5a7080; letter-spacing:0.12em; text-transform:uppercase; "
        "margin-bottom:8px;'>API Endpoint</div>",
        unsafe_allow_html=True,
    )
    custom_url = st.text_input("FastAPI URL", value=API_URL, label_visibility="collapsed")
    if custom_url:
        API_URL = custom_url.rstrip("/")

    st.markdown("<hr/>", unsafe_allow_html=True)

    st.markdown(
        """
        <div style="font-family:'DM Mono',monospace; font-size:10px;
                    color:#5a7080; letter-spacing:0.12em; text-transform:uppercase;
                    margin-bottom:12px;">Input Parameters</div>
        <div style="display:flex; flex-direction:column; gap:6px;">
        """
        + "".join(
            [
                f"""<div style="display:flex; justify-content:space-between; align-items:center;
                            padding:6px 10px; background:#111927; border-radius:6px;
                            border:1px solid #1e2d45;">
                    <span style="font-family:'DM Mono',monospace; font-size:10px;
                                 color:#5a7080;">{k}</span>
                    <span style="font-family:'DM Mono',monospace; font-size:10px;
                                 color:#00e5ff;">✓</span>
                </div>"""
                for k in [
                    "Pregnancies",
                    "Glucose",
                    "BloodPressure",
                    "SkinThickness",
                    "Insulin",
                    "BMI",
                    "DiabetesPedigreeFunction",
                    "Age",
                ]
            ]
        )
        + "</div>",
        unsafe_allow_html=True,
    )

# ── Page Header ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="padding: 12px 0 32px;">
        <div style="display:flex; align-items:baseline; gap:16px; margin-bottom:6px;">
            <span style="font-family:'Syne',sans-serif; font-size:36px; font-weight:800;
                         color:#e8edf5; letter-spacing:-0.03em; line-height:1;">
                Disease Risk
            </span>
            <span style="font-family:'Syne',sans-serif; font-size:36px; font-weight:800;
                         color:#00e5ff; letter-spacing:-0.03em; line-height:1;">
                Prediction
            </span>
        </div>
        <div style="font-family:'DM Mono',monospace; font-size:12px; color:#5a7080;
                    letter-spacing:0.1em; text-transform:uppercase;">
            Clinical Decision Support  ·  Diabetes Risk Assessment  ·  SHAP Explainability
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Patient Input Form ─────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="font-family:'Syne',sans-serif; font-size:18px; font-weight:700;
                color:#e8edf5; letter-spacing:-0.01em; margin-bottom:16px;
                display:flex; align-items:center; gap:10px;">
        <span style="display:inline-block; width:4px; height:20px;
                     background:#00e5ff; border-radius:2px; flex-shrink:0;"></span>
        Patient Input Form
    </div>
    """,
    unsafe_allow_html=True,
)

with st.form("risk_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            "<div style='font-family:\"DM Mono\",monospace; font-size:10px; "
            "color:#5a7080; letter-spacing:0.12em; text-transform:uppercase; "
            "margin-bottom:12px; padding:8px 12px; background:#0d1422; "
            "border-radius:8px; border:1px solid #1e2d45;'>Group A — Obstetric &amp; Metabolic</div>",
            unsafe_allow_html=True,
        )
        pregnancies = st.number_input("Pregnancies", min_value=0.0, max_value=20.0, value=2.0)
        glucose = st.number_input("Glucose", min_value=0.0, max_value=300.0, value=120.0)
        blood_pressure = st.number_input("Blood Pressure", min_value=0.0, max_value=200.0, value=70.0)

    with col2:
        st.markdown(
            "<div style='font-family:\"DM Mono\",monospace; font-size:10px; "
            "color:#5a7080; letter-spacing:0.12em; text-transform:uppercase; "
            "margin-bottom:12px; padding:8px 12px; background:#0d1422; "
            "border-radius:8px; border:1px solid #1e2d45;'>Group B — Body Composition</div>",
            unsafe_allow_html=True,
        )
        skin_thickness = st.number_input("Skin Thickness", min_value=0.0, max_value=120.0, value=20.0)
        insulin = st.number_input("Insulin", min_value=0.0, max_value=1000.0, value=90.0)
        bmi = st.number_input("BMI", min_value=0.0, max_value=100.0, value=30.0)

    with col3:
        st.markdown(
            "<div style='font-family:\"DM Mono\",monospace; font-size:10px; "
            "color:#5a7080; letter-spacing:0.12em; text-transform:uppercase; "
            "margin-bottom:12px; padding:8px 12px; background:#0d1422; "
            "border-radius:8px; border:1px solid #1e2d45;'>Group C — Genetic &amp; Demographic</div>",
            unsafe_allow_html=True,
        )
        dpf = st.number_input(
            "Diabetes Pedigree Function", min_value=0.0, max_value=5.0, value=0.5
        )
        age = st.number_input("Age", min_value=0.0, max_value=120.0, value=45.0)
        st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
        submit = st.form_submit_button("⟶  Analyze Patient Risk")

# ── Prediction Results ─────────────────────────────────────────────────────────
if submit:
    payload = {
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age,
    }
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=20)
        response.raise_for_status()
        result = response.json()

        st.markdown("<hr/>", unsafe_allow_html=True)
        st.markdown(
            """
            <div style="font-family:'Syne',sans-serif; font-size:18px; font-weight:700;
                        color:#e8edf5; letter-spacing:-0.01em; margin-bottom:20px;
                        display:flex; align-items:center; gap:10px;">
                <span style="display:inline-block; width:4px; height:20px;
                             background:#06d6a0; border-radius:2px; flex-shrink:0;"></span>
                Prediction Results
            </div>
            """,
            unsafe_allow_html=True,
        )

        r1, r2, r3 = st.columns(3)
        r1.metric("Prediction", result["prediction"])
        r2.metric("Risk Level", result["risk_level"])
        r3.metric("Risk Probability", f"{float(result['probability']):.1%}")

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        prob = min(max(float(result["probability"]), 0.0), 1.0)
        bar_color = "#06d6a0" if prob < 0.35 else ("#ffb703" if prob < 0.70 else "#ff4d6d")
        st.markdown(
            f"""
            <div style="margin:8px 0 4px; font-family:'DM Mono',monospace;
                        font-size:10px; color:#5a7080; text-transform:uppercase;
                        letter-spacing:0.1em;">
                Risk Probability — {prob:.1%}
            </div>
            <div style="height:10px; background:#111927; border-radius:5px; overflow:hidden;
                        border:1px solid #1e2d45;">
                <div style="height:100%; width:{prob*100:.1f}%;
                             background:linear-gradient(90deg, {bar_color}99, {bar_color});
                             border-radius:5px; transition:width 0.6s ease;"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=prob * 100,
                number={"suffix": "%", "font": {"family": "Syne", "size": 36, "color": "#e8edf5"}},
                title={
                    "text": "DISEASE RISK SCORE",
                    "font": {"family": "DM Mono", "size": 11, "color": "#5a7080"},
                },
                gauge={
                    "axis": {
                        "range": [0, 100],
                        "tickfont": {"family": "DM Mono", "size": 10, "color": "#5a7080"},
                        "tickcolor": "#1e2d45",
                        "tickwidth": 1,
                    },
                    "bar": {"color": bar_color, "thickness": 0.25},
                    "bgcolor": "rgba(0,0,0,0)",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 35], "color": "rgba(6,214,160,0.12)"},
                        {"range": [35, 70], "color": "rgba(255,183,3,0.12)"},
                        {"range": [70, 100], "color": "rgba(255,77,109,0.12)"},
                    ],
                    "threshold": {
                        "line": {"color": bar_color, "width": 2},
                        "thickness": 0.8,
                        "value": prob * 100,
                    },
                },
            )
        )
        gauge.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#e8edf5"},
            height=280,
            margin=dict(t=40, b=20, l=40, r=40),
        )
        st.plotly_chart(gauge, use_container_width=True)

    except requests.RequestException as exc:
        st.error(f"Prediction failed: {exc}")

# ── Model Metrics Dashboard ────────────────────────────────────────────────────
st.markdown("<hr/>", unsafe_allow_html=True)
st.markdown(
    """
    <div style="font-family:'Syne',sans-serif; font-size:18px; font-weight:700;
                color:#e8edf5; letter-spacing:-0.01em; margin-bottom:20px;
                display:flex; align-items:center; gap:10px;">
        <span style="display:inline-block; width:4px; height:20px;
                     background:#7b5ea7; border-radius:2px; flex-shrink:0;"></span>
        Model Metrics Dashboard
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    metrics_response = requests.get(f"{API_URL}/metrics", timeout=20)
    metrics_response.raise_for_status()
    metrics = metrics_response.json()

    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
    m2.metric("F1 Score", f"{metrics['f1_score']:.4f}")
    m3.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")

    roc_curve = metrics.get("roc_curve", {})
    if roc_curve:
        roc_df = pd.DataFrame({"FPR": roc_curve["fpr"], "TPR": roc_curve["tpr"]})
        fig = px.line(
            roc_df,
            x="FPR",
            y="TPR",
            title="ROC Curve — Receiver Operating Characteristic",
            labels={"FPR": "False Positive Rate", "TPR": "True Positive Rate"},
        )
        fig.add_shape(
            type="line",
            x0=0,
            y0=0,
            x1=1,
            y1=1,
            line={"dash": "dot", "color": "#1e2d45", "width": 1.5},
        )
        fig.update_traces(line={"color": "#7b5ea7", "width": 2.5})
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(13,20,34,1)",
            font={"family": "DM Mono", "color": "#5a7080", "size": 11},
            title_font={"family": "Syne", "color": "#e8edf5", "size": 15},
            xaxis=dict(
                gridcolor="#1e2d45",
                gridwidth=1,
                zeroline=False,
                showline=False,
                tickfont={"family": "DM Mono", "size": 10},
            ),
            yaxis=dict(
                gridcolor="#1e2d45",
                gridwidth=1,
                zeroline=False,
                showline=False,
                tickfont={"family": "DM Mono", "size": 10},
            ),
            margin=dict(t=50, b=40, l=50, r=30),
            height=360,
        )
        st.plotly_chart(fig, use_container_width=True)

except requests.RequestException as exc:
    st.warning(f"Could not load backend metrics: {exc}")

# ── SHAP Feature Importance ────────────────────────────────────────────────────
st.markdown("<hr/>", unsafe_allow_html=True)
st.markdown(
    """
    <div style="font-family:'Syne',sans-serif; font-size:18px; font-weight:700;
                color:#e8edf5; letter-spacing:-0.01em; margin-bottom:20px;
                display:flex; align-items:center; gap:10px;">
        <span style="display:inline-block; width:4px; height:20px;
                     background:#00e5ff; border-radius:2px; flex-shrink:0;"></span>
        Explainability — SHAP Feature Importance
    </div>
    """,
    unsafe_allow_html=True,
)

importance_path = MODELS_DIR / "feature_importance.json"
if importance_path.exists():
    feature_importance = json.loads(importance_path.read_text(encoding="utf-8"))
    imp_df = (
        pd.DataFrame(
            [{"feature": f, "importance": s} for f, s in feature_importance.items()]
        )
        .sort_values("importance", ascending=True)
        .reset_index(drop=True)
    )

    max_imp = imp_df["importance"].max()
    imp_df["color"] = imp_df["importance"].apply(
        lambda v: "#00e5ff" if v >= max_imp * 0.7 else ("#7b5ea7" if v >= max_imp * 0.4 else "#1e2d45")
    )

    bar = go.Figure(
        go.Bar(
            x=imp_df["importance"],
            y=imp_df["feature"],
            orientation="h",
            marker=dict(
                color=imp_df["color"],
                line=dict(width=0),
            ),
            text=[f"{v:.4f}" for v in imp_df["importance"]],
            textposition="outside",
            textfont={"family": "DM Mono", "size": 10, "color": "#5a7080"},
        )
    )
    bar.update_layout(
        title={
            "text": "Feature Importance — SHAP Mean |Φ|",
            "font": {"family": "Syne", "color": "#e8edf5", "size": 15},
        },
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,20,34,1)",
        font={"family": "DM Mono", "color": "#5a7080", "size": 11},
        xaxis=dict(
            gridcolor="#1e2d45",
            gridwidth=1,
            zeroline=False,
            showline=False,
            tickfont={"family": "DM Mono", "size": 10},
        ),
        yaxis=dict(
            gridcolor="rgba(0,0,0,0)",
            zeroline=False,
            showline=False,
            tickfont={"family": "DM Mono", "size": 11, "color": "#e8edf5"},
        ),
        margin=dict(t=50, b=40, l=160, r=80),
        height=380,
        bargap=0.35,
    )
    st.plotly_chart(bar, use_container_width=True)
else:
    st.info("Train the model first to generate SHAP explainability artifacts.")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <hr/>
    <div style="display:flex; justify-content:space-between; align-items:center;
                padding:8px 0 24px; flex-wrap:wrap; gap:8px;">
        <div style="font-family:'DM Mono',monospace; font-size:10px; color:#2a3a50;
                    letter-spacing:0.1em;">
            HEALTHAI RISK INTELLIGENCE  ·  FOR CLINICAL USE ONLY
        </div>
        <div style="font-family:'DM Mono',monospace; font-size:10px; color:#2a3a50;
                    letter-spacing:0.1em;">
            MODEL: PIMA DIABETES DATASET  ·  NOT A MEDICAL DIAGNOSIS
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
