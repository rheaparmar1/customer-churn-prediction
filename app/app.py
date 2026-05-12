import os
import sys

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import streamlit as st
from sklearn.model_selection import train_test_split

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH   = os.path.join(BASE_DIR, "models", "best_model.pkl")
DATA_PATH    = os.path.join(BASE_DIR, "data",   "cleaned_telco_churn.csv")
RESULTS_PATH = os.path.join(BASE_DIR, "visuals","model_comparison.csv")
VIS          = os.path.join(BASE_DIR, "visuals")

FEATURE_COLS = [
    "gender","SeniorCitizen","Partner","Dependents","tenure",
    "PhoneService","MultipleLines","InternetService",
    "OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport",
    "StreamingTV","StreamingMovies",
    "Contract","PaperlessBilling","PaymentMethod",
    "MonthlyCharges","TotalCharges",
]

# ── Cached loaders ────────────────────────────────────────────────────────────
@st.cache_resource
def load_pipeline():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_results():
    return pd.read_csv(RESULTS_PATH)

@st.cache_resource
def load_shap_components():
    pipe  = joblib.load(MODEL_PATH)
    pre   = pipe.named_steps["preprocessor"]
    clf   = pipe.named_steps["classifier"]
    df    = pd.read_csv(DATA_PATH)
    X, y  = df.drop(columns=["Churn"]), df["Churn"]
    X_tr, *_ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_tr_t   = pre.transform(X_tr)
    explainer    = shap.LinearExplainer(clf, X_tr_t)
    raw_names    = list(pre.get_feature_names_out())
    clean_names  = [n.split("__", 1)[-1] for n in raw_names]
    return pre, clf, explainer, clean_names

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Dashboard",
    page_icon="assets/icon.png" if os.path.exists(os.path.join(BASE_DIR,"assets","icon.png")) else None,
    layout="wide",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("Churn Intelligence")
st.sidebar.caption("Telco Retention Analytics")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Section",
    ["Executive Summary", "Customer Insights", "Model Evaluation", "Risk Scoring"],
)
st.sidebar.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Executive Summary
# ═══════════════════════════════════════════════════════════════════════════════
if page == "Executive Summary":
    st.title("Customer Churn Dashboard")
    st.markdown(
        "This model predicts whether a telecom customer is likely to cancel their service "
        "based on account details, billing history, and subscribed services."
    )
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Goal")
        st.markdown(
            "Help retention teams identify high-risk customers early "
            "and reduce churn through targeted outreach."
        )
        st.markdown(" ")
        st.subheader("Dataset")
        st.markdown(
            "- 7,032 telecom customers\n"
            "- 19 customer/account features\n"
            "- Churn target: Yes / No"
        )

    with col2:
        st.subheader("Workflow")
        st.markdown(
            "1. Clean and preprocess customer data\n"
            "2. Compare multiple machine learning models\n"
            "3. Optimize for recall to reduce missed churners\n"
            "4. Explain predictions using SHAP\n"
            "5. Generate live churn predictions through the dashboard"
        )

    st.markdown("---")
    st.subheader("Best Model")
    st.info(
        "Logistic Regression achieved the strongest recall performance on the test set "
        "and was selected as the final model."
    )

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Customer Insights
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Customer Insights":
    st.title("Customer Insights")
    st.markdown("Exploratory analysis of the Telco customer base. Key patterns driving churn risk.")
    st.markdown("---")

    visuals = [
        ("churn_distribution.png",
         "1 in 4 customers churned. Class imbalance addressed via SMOTE during training."),
        ("tenure_distribution.png",
         "Short-tenure customers account for the majority of churn. Risk drops sharply after ~24 months."),
        ("monthly_charges_distribution.png",
         "Higher monthly spend correlates with higher churn, likely due to dissatisfaction with plan value."),
        ("contract_churn_rate.png",
         "Month-to-month customers churn at 3-4x the rate of annual contracts. Contract type is the strongest retention lever."),
        ("correlation_heatmap.png",
         "Tenure, MonthlyCharges, and TotalCharges are intercorrelated. Churn has the strongest negative correlation with tenure."),
    ]

    for i in range(0, len(visuals), 2):
        cols = st.columns(2)
        for j, col in enumerate(cols):
            if i + j < len(visuals):
                fname, caption = visuals[i + j]
                path = os.path.join(VIS, fname)
                if os.path.exists(path):
                    col.image(path, use_container_width=True)
                    col.caption(caption)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Model Evaluation
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Model Evaluation":
    st.title("Model Evaluation")
    st.markdown("Stratified 80/20 split. SMOTE applied to training fold only. Sorted by recall.")
    st.markdown("---")

    results = load_results()
    best_idx = results["Recall"].idxmax()

    def highlight_best(row):
        return ["background-color: #d4edda; font-weight: bold"] * len(row) \
            if row.name == best_idx else [""] * len(row)

    styled = (
        results.style
        .apply(highlight_best, axis=1)
        .format({"Precision": "{:.4f}", "Recall": "{:.4f}", "F1": "{:.4f}", "ROC-AUC": "{:.4f}"})
    )
    st.dataframe(styled, use_container_width=True)

    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    best = results.loc[best_idx]
    c1.metric("Precision", f"{best['Precision']:.4f}")
    c2.metric("Recall",    f"{best['Recall']:.4f}")
    c3.metric("F1-Score",  f"{best['F1']:.4f}")
    c4.metric("ROC-AUC",   f"{best['ROC-AUC']:.4f}")

    st.markdown("---")
    st.subheader("Selected Model: Logistic Regression")
    st.markdown(
        "Logistic Regression leads on both recall (77.8%) and ROC-AUC (0.833).  \n\n"
        "- SMOTE synthesizes minority samples via linear interpolation. "
        "Logistic Regression captures this directly; tree models show higher precision but miss 14+ percentage points more churners.  \n"
        "- The one-hot feature space (45 dimensions) favors a linear decision boundary.  \n\n"
        "Deployed as an `imblearn.Pipeline`: ColumnTransformer, SMOTE, LogisticRegression."
    )

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Risk Scoring
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Risk Scoring":
    st.title("Risk Scoring")
    st.markdown("Enter a customer profile to generate a churn probability and retention recommendation.")
    st.markdown("---")

    with st.form("predictor_form"):
        st.subheader("Customer Profile")

        c1, c2, c3, c4 = st.columns(4)
        gender         = c1.selectbox("Gender",          ["Female", "Male"])
        senior         = c2.selectbox("Senior Citizen",  ["No", "Yes"])
        partner        = c3.selectbox("Has Partner",      ["No", "Yes"])
        dependents     = c4.selectbox("Has Dependents",   ["No", "Yes"])

        st.markdown("**Account & Billing**")
        c1, c2, c3 = st.columns(3)
        tenure         = c1.slider("Tenure (months)",    min_value=1,   max_value=72,   value=12)
        monthly        = c2.slider("Monthly Charges ($)", min_value=18,  max_value=119,  value=65)
        total          = c3.slider("Total Charges ($)",   min_value=19,  max_value=8685, value=tenure * monthly)

        c1, c2, c3 = st.columns(3)
        contract       = c1.selectbox("Contract Type",      ["Month-to-month", "One year", "Two year"])
        paperless      = c2.selectbox("Paperless Billing",  ["No", "Yes"])
        payment        = c3.selectbox("Payment Method", [
            "Bank transfer (automatic)", "Credit card (automatic)",
            "Electronic check", "Mailed check",
        ])

        st.markdown("**Phone Services**")
        c1, c2 = st.columns(2)
        phone          = c1.selectbox("Phone Service",   ["No", "Yes"])
        multilines     = c2.selectbox("Multiple Lines",  ["No", "No phone service", "Yes"])

        st.markdown("**Internet Services**")
        c1, c2, c3, c4 = st.columns(4)
        internet       = c1.selectbox("Internet Service",  ["DSL", "Fiber optic", "No"])
        online_sec     = c2.selectbox("Online Security",   ["No", "No internet service", "Yes"])
        online_bak     = c3.selectbox("Online Backup",     ["No", "No internet service", "Yes"])
        device_prot    = c4.selectbox("Device Protection", ["No", "No internet service", "Yes"])

        c1, c2, c3, c4 = st.columns(4)
        tech_sup       = c1.selectbox("Tech Support",      ["No", "No internet service", "Yes"])
        streaming_tv   = c2.selectbox("Streaming TV",      ["No", "No internet service", "Yes"])
        streaming_mov  = c3.selectbox("Streaming Movies",  ["No", "No internet service", "Yes"])

        submitted = st.form_submit_button("Score Customer", type="primary", use_container_width=True)

    # ── Prediction ────────────────────────────────────────────────────────────
    if submitted:
        pipeline = load_pipeline()

        input_df = pd.DataFrame([{
            "gender":           gender,
            "SeniorCitizen":    1 if senior == "Yes" else 0,
            "Partner":          partner,
            "Dependents":       dependents,
            "tenure":           tenure,
            "PhoneService":     phone,
            "MultipleLines":    multilines,
            "InternetService":  internet,
            "OnlineSecurity":   online_sec,
            "OnlineBackup":     online_bak,
            "DeviceProtection": device_prot,
            "TechSupport":      tech_sup,
            "StreamingTV":      streaming_tv,
            "StreamingMovies":  streaming_mov,
            "Contract":         contract,
            "PaperlessBilling": paperless,
            "PaymentMethod":    payment,
            "MonthlyCharges":   float(monthly),
            "TotalCharges":     float(total),
        }])[FEATURE_COLS]

        prob  = float(pipeline.predict_proba(input_df)[0, 1])
        pred  = int(pipeline.predict(input_df)[0])

        st.markdown("---")
        st.subheader("Score")

        r1, r2, r3 = st.columns(3)
        r1.metric("Churn Probability", f"{prob:.1%}")
        r2.metric("Prediction",        "Churn" if pred == 1 else "Retain")

        if prob < 0.30:
            risk_label, risk_fn = "Low Risk", st.success
        elif prob < 0.60:
            risk_label, risk_fn = "Medium Risk", st.warning
        else:
            risk_label, risk_fn = "High Risk", st.error

        r3.metric("Risk Tier", risk_label)
        risk_fn(f"**{risk_label}**: {prob:.1%} probability of churn")

        # ── Recommended action ────────────────────────────────────────────────
        st.subheader("Recommended Action")
        if prob < 0.30:
            st.markdown(
                "No immediate intervention needed.  \n"
                "Enroll in standard loyalty program at next billing cycle."
            )
        elif prob < 0.60:
            st.markdown(
                "**Within 30 days:** Contact customer with a contract upgrade offer or service bundle discount.  \n"
                "Moving from month-to-month to an annual contract reduces churn risk significantly."
            )
        else:
            st.markdown(
                "**Within 7 days:** Escalate to retention team for priority outreach.  \n"
                "Offer a personalized retention package. Consider a rate reduction or free service add-on.  \n"
                "Flag account for weekly monitoring."
            )

        # ── SHAP explanation ──────────────────────────────────────────────────
        st.markdown("---")
        st.subheader("Risk Drivers")
        st.caption("Contribution of each feature to this customer's churn score (log-odds units).")

        try:
            pre, clf, explainer, clean_names = load_shap_components()
            row_t      = pre.transform(input_df)
            shap_vals  = explainer.shap_values(row_t)[0]

            contribs = pd.Series(shap_vals, index=clean_names).sort_values()
            top_neg  = contribs.head(4)
            top_pos  = contribs.tail(4)[::-1]
            display  = pd.concat([top_pos, top_neg])

            fig, ax = plt.subplots(figsize=(8, 4))
            colors  = ["#d73027" if v > 0 else "#4575b4" for v in display.values]
            ax.barh(display.index, display.values, color=colors)
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_xlabel("SHAP value (log-odds contribution to churn)")
            ax.set_title("Feature Contributions: This Customer")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            top2       = contribs.abs().nlargest(2).index.tolist()
            directions = {f: ("increases" if contribs[f] > 0 else "reduces") for f in top2}
            st.info(
                f"Primary drivers: **{top2[0]}** ({directions[top2[0]]} risk) "
                f"and **{top2[1]}** ({directions[top2[1]]} risk)."
            )

        except Exception as e:
            st.warning(f"Live SHAP unavailable ({e}). Showing global feature importance instead.")
            global_top = [
                "tenure", "TotalCharges", "MonthlyCharges",
                "Contract_Month-to-month", "InternetService_Fiber optic",
            ]
            st.markdown("**Top global churn drivers:**")
            for f in global_top:
                st.markdown(f"- {f}")
