import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# ----------------------------------------------------------------------
# App Configuration
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Stroke Risk Estimator",
    page_icon="🧠",
    layout="centered",
)

# ----------------------------------------------------------------------
# Paths & Label Mappings
# ----------------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "stroke_model.pkl")
META_PATH  = os.path.join(os.path.dirname(__file__), "models", "model_meta.pkl")

# Maps one-hot encoded feature names back to plain-English descriptions
# used in the feature contribution display shown to the user.
FEATURE_LABELS = {
    "age":                            "Older age",
    "hypertension":                   "High blood pressure",
    "heart_disease":                  "History of heart disease",
    "avg_glucose_level":              "Elevated blood glucose",
    "bmi":                            "Higher body mass index (BMI)",
    "gender_Female":                  "Female sex",
    "gender_Male":                    "Male sex",
    "ever_married_Yes":               "Being married",
    "ever_married_No":                "Never been married",
    "work_type_Govt_job":             "Government sector employment",
    "work_type_Never_worked":         "Never having worked",
    "work_type_Private":              "Private sector employment",
    "work_type_Self-employed":        "Being self-employed",
    "work_type_children":             "Being a child / dependent",
    "Residence_type_Urban":           "Urban residence",
    "Residence_type_Rural":           "Rural residence",
    "smoking_status_Unknown":         "Unknown smoking history",
    "smoking_status_formerly smoked": "Being a former smoker",
    "smoking_status_never smoked":    "Never having smoked",
    "smoking_status_smokes":          "Currently smoking",
}

# Display labels for work type selectbox
WORK_TYPE_LABELS = {
    "Private":       "Private sector",
    "Self-employed": "Self-employed",
    "Govt_job":      "Government job",
    "children":      "Child / not working",
    "Never_worked":  "Never worked",
}

# Pre-defined input profiles for demo purposes
HIGH_RISK_PRESET = dict(
    age=75, hypertension=1, heart_disease=1, bmi=32.0, avg_glucose_level=210.0,
    smoking_status="smokes", gender="Male", ever_married="Yes",
    work_type="Private", residence_type="Urban",
)
LOW_RISK_PRESET = dict(
    age=28, hypertension=0, heart_disease=0, bmi=22.0, avg_glucose_level=85.0,
    smoking_status="never smoked", gender="Female", ever_married="No",
    work_type="Private", residence_type="Rural",
)

# ----------------------------------------------------------------------
# Model Loading
# Cached with st.cache_resource so the model is loaded once per session,
# not on every user interaction.
# ----------------------------------------------------------------------
@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    meta  = joblib.load(META_PATH)
    return model, meta

model, meta = load_model()

# ----------------------------------------------------------------------
# Inference Utilities
# ----------------------------------------------------------------------
def build_input_df(vals: dict) -> pd.DataFrame:
    """Construct a single-row DataFrame matching the training feature schema."""
    return pd.DataFrame([{
        "age":               vals["age"],
        "gender":            vals["gender"],
        "ever_married":      vals["ever_married"],
        "hypertension":      vals["hypertension"],
        "heart_disease":     vals["heart_disease"],
        "avg_glucose_level": vals["avg_glucose_level"],
        "bmi":               vals["bmi"],
        "smoking_status":    vals["smoking_status"],
        "work_type":         vals["work_type"],
        "Residence_type":    vals["residence_type"],
    }])


def predict_proba(input_df: pd.DataFrame) -> float:
    """Return the model's estimated probability of stroke (class 1)."""
    return float(model.predict_proba(input_df)[:, 1][0])


def get_contributions(input_df: pd.DataFrame):
    """
    Compute per-feature contributions for a single input row.

    Contribution is defined as: coefficient * feature_value
    This is a linear approximation of each feature's impact on the log-odds,
    appropriate for logistic regression models.

    Returns a list of (label, contribution) tuples sorted descending by value.
    """
    prep = model.named_steps["prep"]
    clf  = model.named_steps["clf"]

    X_t = prep.transform(input_df)
    if hasattr(X_t, "toarray"):
        X_t = X_t.toarray()
    x = X_t[0]

    cat_feats = prep.named_transformers_["cat"].get_feature_names_out(meta["cat_cols"])
    all_feats = list(cat_feats) + list(meta["num_cols"])
    coefs     = clf.coef_[0]

    pairs = [
        (FEATURE_LABELS.get(f, f), float(coefs[i] * x[i]))
        for i, f in enumerate(all_feats)
        if abs(coefs[i] * x[i]) > 1e-10
    ]
    pairs.sort(key=lambda p: p[1], reverse=True)
    return pairs

# ----------------------------------------------------------------------
# Session State Initialization
# Default values are set once per session; subsequent reruns preserve
# user-modified values via Streamlit's session_state mechanism.
# ----------------------------------------------------------------------
DEFAULTS = dict(
    age=50, gender="Male", ever_married="No",
    hypertension=0, heart_disease=0, bmi=27.0, avg_glucose_level=100.0,
    smoking_status="never smoked", work_type="Private", residence_type="Urban",
)
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ----------------------------------------------------------------------
# Header & Disclaimer
# ----------------------------------------------------------------------
st.title("Stroke Risk Estimator")
st.caption(
    "For educational purposes only — not medical advice. "
    "Consult a qualified healthcare provider for any health concerns."
)
st.warning(
    "⚠️ **Important:** This tool is for educational purposes only and is not a substitute "
    "for professional medical advice. It was built using a small, imbalanced dataset and "
    "does not account for many clinical factors. Do not use this to make health decisions."
)
st.markdown("---")

# ----------------------------------------------------------------------
# Demo Presets & Reset
# Allows quick population of inputs for demonstration or grading purposes.
# ----------------------------------------------------------------------
col_pre1, col_pre2, col_pre3 = st.columns(3)
with col_pre1:
    if st.button("Load High Risk Example", use_container_width=True):
        for k, v in HIGH_RISK_PRESET.items():
            st.session_state[k] = v
        st.rerun()
with col_pre2:
    if st.button("Load Low Risk Example", use_container_width=True):
        for k, v in LOW_RISK_PRESET.items():
            st.session_state[k] = v
        st.rerun()
with col_pre3:
    if st.button("Reset to Defaults", use_container_width=True):
        for k, v in DEFAULTS.items():
            st.session_state[k] = v
        st.rerun()

st.markdown("---")

# ----------------------------------------------------------------------
# Input Form — Section 1: Demographics
# ----------------------------------------------------------------------
st.subheader("About You")
st.caption("Basic demographic information used by the model.")
col1, col2, col3 = st.columns(3)
with col1:
    st.slider("Age", min_value=1, max_value=100, key="age")
with col2:
    st.selectbox("Gender", options=["Male", "Female"], key="gender")
with col3:
    st.selectbox("Ever Married?", options=["Yes", "No"], key="ever_married")

# ----------------------------------------------------------------------
# Input Form — Section 2: Clinical Factors
# ----------------------------------------------------------------------
st.subheader("Your Health")
st.caption("Clinical factors that are strongly associated with stroke risk.")
col4, col5 = st.columns(2)
with col4:
    st.selectbox(
        "High Blood Pressure (Hypertension)?",
        options=[0, 1],
        format_func=lambda x: "Yes" if x else "No",
        key="hypertension",
        help="High blood pressure is typically defined as 130/80 mmHg or higher.",
    )
    st.selectbox(
        "Heart Disease?",
        options=[0, 1],
        format_func=lambda x: "Yes" if x else "No",
        key="heart_disease",
        help="Includes conditions like coronary artery disease, prior heart attack, or heart failure.",
    )
with col5:
    st.slider(
        "BMI",
        min_value=10.0, max_value=60.0, step=0.1,
        key="bmi",
        help="BMI under 18.5 is underweight, 18.5–24.9 is normal, 25–29.9 is overweight, 30+ is obese.",
    )
    st.slider(
        "Average Glucose Level (mg/dL)",
        min_value=50.0, max_value=300.0, step=0.5,
        key="avg_glucose_level",
        help="Normal fasting glucose is typically 70–100 mg/dL. Diabetic range is above 126 mg/dL.",
    )

# ----------------------------------------------------------------------
# Input Form — Section 3: Lifestyle Factors
# ----------------------------------------------------------------------
st.subheader("Your Lifestyle")
st.caption("Lifestyle factors included in the dataset. Smoking status has the most impact here.")
col6, col7, col8 = st.columns(3)
with col6:
    st.selectbox(
        "Smoking Status",
        options=["never smoked", "formerly smoked", "smokes", "Unknown"],
        key="smoking_status",
    )
with col7:
    st.selectbox(
        "Work Type",
        options=list(WORK_TYPE_LABELS.keys()),
        format_func=lambda x: WORK_TYPE_LABELS[x],
        key="work_type",
    )
with col8:
    st.selectbox("Residence Type", options=["Urban", "Rural"], key="residence_type")

st.markdown("---")

# ----------------------------------------------------------------------
# Prediction & Results
# Triggered on button click. All inference happens here using the
# current session_state values.
# ----------------------------------------------------------------------
if st.button("Calculate My Risk", type="primary", use_container_width=True):
    vals     = {k: st.session_state[k] for k in DEFAULTS}
    input_df = build_input_df(vals)
    prob     = predict_proba(input_df)

    st.markdown("---")
    st.subheader("Your Risk Assessment")

    # Gauge visualization
    # Color bands align with the model's decision threshold (0.70):
    #   0–40%:   Low risk (green)
    #   40–70%:  Moderate risk (orange)
    #   70–100%: High risk (red)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%", "font": {"size": 44, "color": "white"}},
        gauge={
            "axis": {
                "range": [0, 100],
                "tickwidth": 1,
                "tickcolor": "white",
                "tickfont": {"color": "white"},
            },
            "bar": {"color": "white", "thickness": 0.025},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 40],   "color": "#27ae60"},  # green:  low
                {"range": [40, 70],  "color": "#e67e22"},  # orange: moderate
                {"range": [70, 100], "color": "#c0392b"},  # red:    high
            ],
            "threshold": {
                "line": {"color": "white", "width": 4},
                "thickness": 0.85,
                "value": prob * 100,
            },
        },
    ))
    fig.update_layout(
        height=260,
        margin=dict(t=30, b=0, l=30, r=30),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "white"},
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(f"**Estimated stroke probability: {prob * 100:.1f}%**")

    # Risk classification using thresholds aligned to the gauge bands
    if prob < 0.40:
        st.success(
            "**Low Risk** — Your profile suggests a relatively low stroke risk "
            "based on this model's analysis."
        )
        risk_level = "low"
    elif prob < 0.70:
        st.warning(
            "**Moderate Risk** — Some factors in your profile are associated "
            "with elevated stroke risk."
        )
        risk_level = "moderate"
    else:
        st.error(
            "**High Risk** — Multiple factors in your profile are strongly "
            "associated with elevated stroke risk. Please speak with a healthcare provider."
        )
        risk_level = "high"

    # Personalized summary card using user's actual input values
    hyp_text = "high blood pressure" if vals["hypertension"] == 1 else "no high blood pressure"
    hd_text  = "heart disease" if vals["heart_disease"] == 1 else "no heart disease"
    st.info(
        f"Based on your profile — a {vals['age']}-year-old {vals['gender'].lower()} "
        f"with {hyp_text} and {hd_text} — here is your estimated risk."
    )

    # Feature contribution breakdown
    # Positive contributions push risk up; negative push it down.
    # Top 3 from each direction are shown to the user.
    contribs     = get_contributions(input_df)
    pushing_up   = [(lbl, c) for lbl, c in contribs if c > 0][:3]
    pushing_down = [(lbl, c) for lbl, c in contribs if c < 0]
    pushing_down = pushing_down[-3:][::-1]  # three most negative, strongest first

    st.markdown("---")
    col_up, col_dn = st.columns(2)
    with col_up:
        st.markdown("**Top factors raising your risk**")
        if pushing_up:
            for lbl, _ in pushing_up:
                st.markdown(f"- {lbl}")
        else:
            st.markdown("*No notable risk-raising factors found.*")
    with col_dn:
        st.markdown("**Top factors lowering your risk**")
        if pushing_down:
            for lbl, _ in pushing_down:
                st.markdown(f"- {lbl}")
        else:
            st.markdown("*No notable risk-lowering factors found.*")

    # ----------------------------------------------------------------------
    # Personalized Prevention Tips
    # Tips are conditionally rendered based on the user's actual input values,
    # not just their risk bucket, so advice is relevant to their specific profile.
    # ----------------------------------------------------------------------
    st.markdown("---")
    st.subheader("What you can do")

    if risk_level == "low":
        st.markdown("Your current profile looks healthy — keep it that way:")
        st.markdown("- **Stay active.** Even 30 minutes of walking per day reduces cardiovascular risk.")
        st.markdown("- **Eat well.** Prioritize vegetables, fruits, and whole grains; limit salt and processed foods.")
        st.markdown("- **Check in annually.** Regular blood pressure and glucose checks catch problems early.")
        if vals["smoking_status"] == "smokes":
            st.markdown("- **Quit smoking.** Even at low overall risk, smoking significantly raises your stroke chance.")
        elif vals["smoking_status"] == "formerly smoked":
            st.markdown("- **Stay smoke-free.** Quitting was one of the best things you could have done — keep it up.")
        else:
            st.markdown("- **Don't start smoking.** If you don't smoke, that's one of the best things you can do.")

    elif risk_level == "moderate":
        st.markdown("There are some manageable factors in your profile — consider these steps:")
        if vals["hypertension"] == 1:
            st.markdown("- **Manage your blood pressure.** Hypertension is the leading modifiable stroke risk factor — work with your doctor on a treatment plan.")
        else:
            st.markdown("- **Monitor your blood pressure.** Even without a current diagnosis, regular checks are important.")
        if vals["avg_glucose_level"] > 126:
            st.markdown("- **Control blood sugar.** Your glucose level is in a range associated with diabetes — speak with your doctor.")
        else:
            st.markdown("- **Watch your glucose.** Keep monitoring it over time, especially if it trends upward.")
        if vals["smoking_status"] == "smokes":
            st.markdown("- **Quit smoking.** This is one of the highest-impact changes you can make right now.")
        elif vals["smoking_status"] == "formerly smoked":
            st.markdown("- **Stay smoke-free.** Your risk is already lower than active smokers — don't go back.")
        if vals["bmi"] > 25:
            st.markdown("- **Work toward a healthy weight.** Even modest BMI reductions lower cardiovascular risk.")
        st.markdown("- **Talk to your doctor.** Share these results and ask about your personal risk picture.")

    else:
        st.markdown("Your profile has several factors associated with high stroke risk — please take this seriously:")
        st.markdown("- **See a doctor.** This tool is not a diagnosis, but these results warrant a professional evaluation.")
        if vals["hypertension"] == 1 or vals["heart_disease"] == 1:
            st.markdown("- **Manage hypertension and heart disease.** These are the strongest modifiable risk factors in your profile.")
        if vals["smoking_status"] == "smokes":
            st.markdown("- **Quit smoking now.** Quitting is the single most impactful lifestyle change you can make.")
        elif vals["smoking_status"] == "formerly smoked":
            st.markdown("- **Stay smoke-free.** Your history still carries some risk — don't return to smoking.")
        if vals["avg_glucose_level"] > 126:
            st.markdown("- **Control glucose levels.** Your reading suggests possible diabetes — work closely with your care team.")
        if vals["bmi"] > 30:
            st.markdown("- **Address your BMI.** Obesity adds meaningful cardiovascular strain on top of your other risk factors.")
        if vals["age"] > 65:
            st.markdown("- **Age is a factor you can't change — but others you can.** Focus energy on the modifiable risks above.")

    # F.A.S.T. stroke warning signs — shown to all users regardless of risk level
    st.info(
        "**Know the stroke warning signs**\n\n"
        "Remember **F.A.S.T.**:\n"
        "- **F** — Face drooping: Is one side of the face drooping or numb?\n"
        "- **A** — Arm weakness: Is one arm weak or numb?\n"
        "- **S** — Speech difficulty: Is speech slurred or hard to understand?\n"
        "- **T** — Time to call 911: If you see any of these signs, call emergency services immediately."
    )

# ----------------------------------------------------------------------
# Model Documentation (collapsed by default)
# Contains dataset info, model architecture, evaluation metrics,
# threshold selection rationale, and known limitations.
# ----------------------------------------------------------------------
with st.expander("About this model"):
    st.markdown("""
**Dataset**
Kaggle Healthcare Stroke Dataset — ~5,110 patients after cleaning a small "Other" gender
category and imputing missing BMI values with the training-set median.
Roughly 4.9% of patients had a stroke (severe class imbalance).

**Model**
Logistic Regression with balanced class weights (`class_weight='balanced'`),
trained on 80% of the data (stratified split).
Categorical features are one-hot encoded; numerics pass through unchanged.

**Key metrics** (5-fold stratified cross-validation on the full dataset)
| Metric | Mean | Std |
|---|---|---|
| ROC-AUC | 0.8376 | ± 0.0202 |
| PR-AUC (Avg. Precision) | 0.2008 | ± 0.0383 |

**Decision threshold**
The model outputs a probability. A decision threshold of **0.70** was selected on a
held-out validation set (guardrails: recall ≥ 70%, precision ≥ 10%) to avoid the
"predict everyone as stroke" failure mode, then rounded for clarity.

**Limitations**
- Trained on a relatively small dataset; may not generalize to all populations.
- Does not account for family history, ethnicity, medications, or many other clinical factors.
- BMI and glucose are entered as single snapshots, not tracked over time.
- ⚠️ **Known artifact: `work_type = children`** — This feature has the largest coefficient in the model, but it is not a real clinical finding. In the Kaggle dataset, patients labeled as "children" happen to correlate with stroke cases in a way that does not reflect real-world medicine. This coefficient should not be interpreted as meaning children are at high stroke risk. It is a quirk of this specific dataset.
- **This tool is strictly educational and must never replace clinical assessment.**
    """)