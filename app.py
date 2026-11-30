import re
import time
import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Dehydration Risk Predictor", page_icon="💧", layout="wide")

# ==============================================================================
# 1. PERMANENT LIVE GOOGLE SHEET TELEMETRY ENDPOINT
# ==============================================================================
MASTER_TELEMETRY_SHEET_URL = "https://docs.google.com/spreadsheets/d/1IekRAh6BiHMgr_Ca0rUZVvJinx4vphiqTOFGP4qt8Ok/edit?usp=sharing"

# Load trained model & evaluation metrics
artifact = joblib.load("dehydration_model.pkl")
model = artifact["pipeline"]
model_name = artifact["model_name"]
metrics_df = pd.read_csv("model_metrics.csv")

if "live_history" not in st.session_state:
    st.session_state.live_history = []


def classify_risk(prob):
    if prob < 0.35:
        return "LOW RISK (Hydrated)", "#2ecc71"
    elif prob < 0.65:
        return "MODERATE RISK (Monitor Intake)", "#f39c12"
    else:
        return "HIGH RISK (Dehydration Likely)", "#e74c3c"


def make_gauge(prob):
    label, color = classify_risk(prob)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(prob * 100, 1),
        number={"suffix": "%"},
        title={"text": f"Live Dehydration Risk<br><span style='font-size:0.8em;color:{color}'>{label}</span>"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 35], "color": "rgba(46, 204, 113, 0.2)"},
                {"range": [35, 65], "color": "rgba(243, 156, 18, 0.2)"},
                {"range": [65, 100], "color": "rgba(231, 76, 60, 0.2)"},
            ],
        },
    ))
    fig.update_layout(height=310, margin=dict(l=20, r=20, t=60, b=20))
    return fig


def watch_to_model_features(age, gender, weight_kg, water_ml, avg_hr, steps, duration_min=60):
    hr_factor = max(0.5, (avg_hr - 65.0) / 60.0)
    step_factor = 1.0 + min(0.6, steps / 10000.0)
    est_sweat_L = round(min(0.90, max(0.10, 0.0035 * weight_kg * hr_factor * step_factor * (duration_min / 60.0))), 3)
    est_salt_mg = round(est_sweat_L * 1100.0, 1)
    est_osmolality = round(115.0 + (est_sweat_L * 145.0) - (water_ml * 0.08), 1)
    est_osmolality = max(50.0, min(300.0, est_osmolality))

    return pd.DataFrame([{
        "age": age,
        "gender": gender,
        "initial weight": weight_kg,
        "water difference": water_ml,
        "accumulated sweat final S2": est_sweat_L,
        "salt loss final S2": est_salt_mg,
        "sweat osmolality (mmol/kg)": est_osmolality,
    }])


def normalize_sheet_orientation(df):
    if df is None or df.empty:
        return None
    df.columns = [str(c).strip() for c in df.columns]

    first_col_vals = [str(v).strip().lower() for v in df.iloc[:, 0].dropna().tolist()]
    known_keys = ("heart", "bpm", "step", "water", "hydra", "weight", "energy", "kcal", "calor")
    if any(any(k in val for k in known_keys) for val in first_col_vals):
        rows = [[df.columns[0], df.columns[-1]]] + df.iloc[:, [0, -1]].values.tolist()
        kv = {}
        for k, v in rows:
            key = str(k).strip()
            if key and key.lower() != "nan":
                kv[key] = v
        return pd.DataFrame([kv])

    return df


def extract_latest_numeric(df, col_keywords, agg_mode="last", ignore_zero=False):
    if df is None or df.empty:
        return None
    df.columns = [str(c).strip() for c in df.columns]

    target_col = None
    for col in df.columns:
        low = col.lower()
        if any(k in low for k in col_keywords):
            target_col = col
            break

    if target_col is None:
        return None

    cleaned = df[target_col].astype(str).str.replace(",", "", regex=False)
    series = pd.to_numeric(cleaned, errors="coerce").dropna()
    if ignore_zero:
        series = series[series > 0]
    if series.empty:
        return None

    return float(series.sum()) if agg_mode == "sum" else float(series.iloc[-1])


def fetch_live_sheet(url):
    url = url.strip()
    if not url or url.startswith("PASTE_"):
        return None

    sheet_match = re.search(r"/spreadsheets/d/([a-zA-Z0-9_-]+)", url)
    drive_match = re.search(r"/file/d/([a-zA-Z0-9_-]+)", url)

    if sheet_match:
        sheet_id = sheet_match.group(1)
        url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv&sheet=Sheet1"
    elif drive_match:
        file_id = drive_match.group(1)
        url = f"https://drive.google.com/uc?export=download&id={file_id}"

    sep = "&" if "?" in url else "?"
    try:
        raw_df = pd.read_csv(f"{url}{sep}_t={int(time.time())}")
        return normalize_sheet_orientation(raw_df)
    except Exception as e:
        st.warning(f"⚠️ Google Sheet unreachable ({e}). Ensure sharing is set to **Anyone with the link** (Viewer).")
        return None


st.title("💧 ML-Based Dehydration Risk Prediction System")
st.caption(f"Live Telemetry & Decision Support | Active Classifier: **{model_name}** | Cohort Size: n = 200")

tab1, tab2, tab3, tab4 = st.tabs([
    "🔴 Live Watch Monitor",
    "🎛️ Interactive Risk Predictor",
    "📡 Simulated Stream Demo",
    "📊 Model Benchmark & Charts"
])

# --- TAB 1: ISOLATED LIVE POLLING FRAGMENT ---
with tab1:
    st.subheader("Real-Time Smartwatch & Cloud Telemetry Stream")
    st.write(
        "Polls your live Google Sheet telemetry stream independently without interrupting the other tabs. "
        "Any new row added by Health Sync or edited manually updates the risk gauge automatically."
    )

    col_cfg, col_live = st.columns([1, 1.3])
    with col_cfg:
        live_active = st.toggle("🔴 Enable Live Auto-Monitor", value=True)
        poll_sec = st.select_slider("Refresh Interval (seconds)", options=[3, 5, 10, 15, 30], value=5)

        sheet_url = st.text_input(
            "🔗 Permanent Google Sheet Telemetry URL",
            value=MASTER_TELEMETRY_SHEET_URL,
        )

        st.markdown("**Subject Baseline**")
        c_b1, c_b2 = st.columns(2)
        w_age = c_b1.number_input("Age (years)", 18, 70, 21, key="w_age")
        w_gender = c_b2.selectbox("Gender", ["male", "female"], key="w_gender")

        demo_override = st.toggle("🎛️ Manual Viva Override (Test Live Changes)", value=False)
        if demo_override:
            ov_hr = st.slider("Override Heart Rate (BPM)", 60, 180, 142)
            ov_steps = st.slider("Override Steps", 0, 20000, 9500, step=250)
            ov_water = st.slider("Override Water Intake (mL)", 0, 1500, 250, step=50)

        if st.button("🗑️ Clear Live History"):
            st.session_state.live_history = []

    with col_live:
        refresh_interval = poll_sec if (live_active and not demo_override) else None

        @st.fragment(run_every=refresh_interval)
        def render_live_telemetry():
            df_stream = fetch_live_sheet(sheet_url)

            live_hr = extract_latest_numeric(df_stream, ["heart", "bpm", "pulse"], agg_mode="last", ignore_zero=True)
            live_steps = extract_latest_numeric(df_stream, ["step", "count"], agg_mode="last")
            live_water = extract_latest_numeric(df_stream, ["water", "hydra", "ml"], agg_mode="last")
            live_weight = extract_latest_numeric(df_stream, ["weight", "kg"], agg_mode="last")
            live_kcal = extract_latest_numeric(df_stream, ["energy", "kcal", "calor"], agg_mode="last")

            if demo_override:
                cur_hr = float(ov_hr)
                cur_steps = float(ov_steps)
                cur_water = float(ov_water)
                cur_weight = live_weight if live_weight is not None else 78.0
                cur_kcal = live_kcal if live_kcal is not None else 640.0
                badge = "Viva Override"
            else:
                cur_hr = live_hr if live_hr is not None else 100.0
                cur_steps = live_steps if live_steps is not None else 7722.0
                cur_water = live_water if live_water is not None else 500.0
                cur_weight = live_weight if live_weight is not None else 78.0
                cur_kcal = live_kcal if live_kcal is not None else 640.0
                badge = "LIVE Sheet" if df_stream is not None else "Baseline"

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Heart Rate", f"{int(cur_hr)} BPM", delta=badge)
            m2.metric("Today's Steps", f"{int(cur_steps):,}", delta=badge)
            m3.metric("Water Intake", f"{int(cur_water)} mL", delta=badge)
            m4.metric("Weight", f"{cur_weight:.1f} kg", delta=badge)
            m5.metric("Energy Burned", f"{int(cur_kcal)} kcal", delta=badge)

            model_input = watch_to_model_features(
                w_age, w_gender, cur_weight, cur_water, cur_hr, cur_steps, duration_min=60
            )
            prob = float(model.predict_proba(model_input)[0, 1])
            st.plotly_chart(make_gauge(prob), width="stretch")

            now_str = time.strftime("%H:%M:%S")
            st.session_state.live_history.append({
                "Time": now_str,
                "Heart Rate (BPM)": round(cur_hr, 1),
                "Steps": int(cur_steps),
                "Water (mL)": round(cur_water, 0),
                "Risk (%)": round(prob * 100, 1)
            })
            st.session_state.live_history = st.session_state.live_history[-30:]

            if len(st.session_state.live_history) > 1:
                hist_df = pd.DataFrame(st.session_state.live_history).set_index("Time")
                st.line_chart(hist_df[["Risk (%)", "Heart Rate (BPM)"]])

            with st.expander("View Mapped Biomarker Vector (Physiological Proxy Bridge)"):
                st.dataframe(model_input, width="stretch")

            if demo_override:
                st.info("🎛️ **Manual Viva Override active** — move the sliders on the left to demonstrate real-time risk response.")
            elif live_active:
                st.caption(f"🟢 Live stream active — polling Google Sheet every {poll_sec}s (Last check: {now_str})")
            else:
                st.info("Switch on **🔴 Enable Live Auto-Monitor** to continuously poll your Google Sheet stream.")

        render_live_telemetry()

# --- TAB 2: SINGLE SUBJECT INTERACTIVE PREDICTION ---
with tab2:
    col1, col2 = st.columns([1, 1.2])
    with col1:
        st.subheader("Subject & Biomarker Inputs")
        age = st.slider("Age (years)", 19, 60, 35)
        gender = st.selectbox("Gender", ["male", "female"])
        weight = st.number_input("Initial Body Weight (kg)", 40.0, 120.0, 70.5, step=0.5)
        water_intake = st.slider("Cumulative Fluid Intake (mL)", 0, 600, 310, step=10)
        sweat_loss = st.slider("Accumulated Sweat Loss (L)", 0.10, 0.90, 0.43, step=0.01)
        salt_loss = st.slider("Estimated Salt Loss (mg)", 100.0, 1000.0, 470.0, step=10.0)
        sweat_osm = st.slider("Sweat Osmolality (mmol/kg)", 40.0, 400.0, 160.0, step=2.0)

    with col2:
        input_df = pd.DataFrame([{
            "age": age,
            "gender": gender,
            "initial weight": weight,
            "water difference": water_intake,
            "accumulated sweat final S2": sweat_loss,
            "salt loss final S2": salt_loss,
            "sweat osmolality (mmol/kg)": sweat_osm,
        }])

        prob = float(model.predict_proba(input_df)[0, 1])
        st.plotly_chart(make_gauge(prob), width="stretch")

        st.info(
            "**System Note:** Risk probability is estimated by fusing fluid intake with sweat "
            "volume and electrolyte loss markers. This prototype is designed for academic research "
            "and decision-support demonstration, not clinical diagnosis."
        )

# --- TAB 3: SIMULATED WEARABLE STREAM ---
with tab3:
    st.subheader("Simulated Continuous Monitoring Stream")
    st.write("Demonstrates sequential inference as sweat and electrolyte loss rise without fluid replenishment.")
    if st.button("▶️ Run 10-Step Monitoring Simulation"):
        chart_slot = st.empty()
        table_slot = st.empty()
        history = []

        for step in range(1, 11):
            sim_sweat = round(0.15 + step * 0.055, 3)
            sim_salt = round(160 + step * 55, 1)
            sim_osm = round(100 + step * 8.0, 1)
            sim_water = 380 if step < 4 else 110

            row = pd.DataFrame([{
                "age": 24,
                "gender": "male",
                "initial weight": 70.0,
                "water difference": sim_water,
                "accumulated sweat final S2": sim_sweat,
                "salt loss final S2": sim_salt,
                "sweat osmolality (mmol/kg)": sim_osm,
            }])
            p = float(model.predict_proba(row)[0, 1])
            lbl, _ = classify_risk(p)

            history.append({
                "Elapsed Time (min)": step * 15,
                "Fluid Intake (mL)": sim_water,
                "Sweat Loss (L)": sim_sweat,
                "Sweat Osmolality (mmol/kg)": sim_osm,
                "Dehydration Risk (%)": round(p * 100, 1),
                "Predicted Category": lbl
            })
            hist_df = pd.DataFrame(history)
            chart_slot.line_chart(hist_df.set_index("Elapsed Time (min)")["Dehydration Risk (%)"])
            table_slot.dataframe(hist_df, width="stretch")
            time.sleep(0.7)

# --- TAB 4: MODEL METRICS & CHARTS ---
with tab4:
    st.subheader("Model Evaluation Benchmark (80/20 Stratified Split & 5-Fold CV)")
    st.dataframe(metrics_df, width="stretch")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.image("model_comparison.png", caption="Model Comparison")
    with c2:
        st.image("confusion_matrix.png", caption="Best Model Confusion Matrix")
    with c3:
        st.image("feature_importance.png", caption="Feature Importance Ranking")
