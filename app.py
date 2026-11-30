from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------
# Customer Churn Prediction | Academic Results Dashboard
# ---------------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

# Theme and layout styling
st.markdown(
    """
    
<style>
/* Main application */
.stApp {
    background: #0b1220;
    color: #e8eef8;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #111f33;
    border-right: 1px solid #304762;
}

[data-testid="stSidebar"] * {
    color: #dce8f5 !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #ffffff !important;
}

/* Sidebar navigation */
[data-testid="stSidebar"] label {
    color: #e4edf8 !important;
    font-weight: 500;
}

/* Header */
[data-testid="stHeader"] {
    background: #0b1220;
}

/* Main headings */
h1, h2, h3 {
    color: #ffffff !important;
}

/* Paragraphs and captions */
.stApp p,
.stApp li {
    color: #d5e0ed;
}

.stCaption,
[data-testid="stCaptionContainer"] {
    color: #aebed1 !important;
}

/* KPI cards */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #1a304c, #14253c);
    border: 1px solid #385574;
    padding: 16px 18px;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #c3d4e8 !important;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
}

/* Hero section */
.hero {
    padding: 25px 28px;
    border: 1px solid #385574;
    border-radius: 18px;
    background: linear-gradient(120deg, #183653, #101f34 70%);
    margin-bottom: 18px;
}

.hero-kicker {
    color: #70d6df;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}

.hero-title {
    color: #ffffff;
    font-size: 2rem;
    font-weight: 750;
    margin: 7px 0;
}

.hero-sub {
    color: #d0deed;
    font-size: 1rem;
}

/* Information boxes */
.note {
    padding: 13px 16px;
    border-left: 3px solid #70d6df;
    background: #172d47;
    border-radius: 8px;
    color: #e8f1fa;
}

/* Data tables */
[data-testid="stDataFrame"] {
    border: 1px solid #385574;
    border-radius: 10px;
}

/* Select boxes */
.stSelectbox label {
    color: #e5edf7 !important;
}

/* Dividers */
hr {
    border-color: #38506b;
}
</style>

    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_csv(filename):
    path = RESULTS / filename
    if not path.exists():
        return None
    return pd.read_csv(path)


comparison = load_csv("model_comparison.csv")
distribution = load_csv("class_distribution.csv")
dtw_settings = load_csv("robustness_dtw_settings.csv")
thresholds = load_csv("robustness_label_threshold.csv")
importance = load_csv("feature_importance_xgb_dtw.csv")
class_metrics = load_csv("per_class_metrics.csv")
predictions = load_csv("test_predictions.csv")
cleaning = load_csv("cleaning_report.csv")

# Sidebar
st.sidebar.markdown("## 📊 CHURN LAB")
st.sidebar.caption("Machine Learning Research Dashboard")
st.sidebar.divider()
page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Model Performance",
        "DTW Analysis",
        "Customer Insights",
        "Project Methodology",
    ],
)
st.sidebar.divider()
st.sidebar.caption("MSc Artificial Intelligence")
st.sidebar.caption("Academic project • Results from saved experiments")


def section_title(title, subtitle=None):
    st.markdown(f"## {title}")
    if subtitle:
        st.caption(subtitle)


def require_data(data, filename):
    if data is None:
        st.error(f"Missing file: results/{filename}. Check that app.py is in the project root.")
        st.stop()
    return data


# --------------------------- OVERVIEW ---------------------------
if page == "Overview":
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">Machine Learning • Customer Analytics</div>
          <div class="hero-title">Customer Churn Prediction</div>
          <div class="hero-sub">
            Evaluating XGBoost and Dynamic Time Warping behavioural features
            for three-class customer inactivity prediction.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    comp = require_data(comparison, "model_comparison.csv")
    dist = require_data(distribution, "class_distribution.csv")
    test_row = dist.loc[dist["split"].astype(str).str.lower() == "test"]
    test_n = int(test_row["total"].iloc[0]) if not test_row.empty else 0
    best_row = comp.loc[comp["test_macro_f1"].idxmax()]
    xgb = comp.loc[comp["model"].astype(str).str.lower() == "xgboost"]
    xgb_dtw = comp.loc[comp["model"].astype(str).str.lower().str.contains("xgboost") &
                       comp["model"].astype(str).str.lower().str.contains("dtw")]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test observations", f"{test_n:,}")
    c2.metric("Models evaluated", f"{len(comp)}")
    c3.metric("Best test Macro-F1", f"{best_row['test_macro_f1']:.4f}",
              str(best_row["model"]))
    if not xgb.empty and not xgb_dtw.empty:
        delta = float(xgb_dtw.iloc[0]["test_macro_f1"] - xgb.iloc[0]["test_macro_f1"])
        c4.metric("DTW vs XGBoost", f"{delta:+.4f}", "Macro-F1 difference")
    else:
        c4.metric("Prediction classes", "3", "Active • At-risk • Inactive")

    st.divider()
    left, right = st.columns([1.05, 1.4])
    with left:
        section_title("Customer class distribution", "Chronological test split")
        test_dist = dist.loc[dist["split"].astype(str).str.lower() == "test"]
        if not test_dist.empty:
            row = test_dist.iloc[0]
            class_df = pd.DataFrame({
                "Class": ["Active", "At-risk", "Inactive"],
                "Customers": [row["Active"], row["At-risk"], row["Inactive"]],
            })
            fig = px.pie(class_df, names="Class", values="Customers", hole=0.62)
            fig.update_traces(textposition="inside", textinfo="percent+label")
            fig.update_layout(
                template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=10,b=10,l=10,r=10),
                legend_title_text=""
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Test split not found in class distribution.")
    with right:
        section_title("Model leaderboard", "Test Macro-F1 • higher is better")
        chart = comp.sort_values("test_macro_f1", ascending=True)
        fig = px.bar(chart, x="test_macro_f1", y="model", orientation="h",
                     text=chart["test_macro_f1"].map(lambda x: f"{x:.4f}"))
        fig.update_traces(marker_color="#36b8c5", textposition="outside", cliponaxis=False)
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)", xaxis_title="Macro-F1",
            yaxis_title="", margin=dict(t=15,b=20,l=5,r=45),
            xaxis=dict(range=[0, min(1.0, chart["test_macro_f1"].max() + 0.12)])
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        """
        <div class="note">
        <b>Key finding:</b> Logistic Regression achieved the highest test Macro-F1 in the
        supplied comparison. Under the baseline label definition, XGBoost + DTW scored
        slightly below conventional XGBoost. DTW therefore does not show a consistent
        aggregate performance improvement in this experiment.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ------------------------ MODEL PERFORMANCE ------------------------
elif page == "Model Performance":
    comp = require_data(comparison, "model_comparison.csv")
    section_title("Model Performance", "Compare predictive quality and computational cost across evaluated models.")

    metric = st.selectbox("Performance metric", ["test_macro_f1", "test_balanced_acc", "val_macro_f1"],
                          format_func=lambda x: {
                              "test_macro_f1": "Test Macro-F1",
                              "test_balanced_acc": "Test balanced accuracy",
                              "val_macro_f1": "Validation Macro-F1",
                          }[x])
    chart = comp.sort_values(metric, ascending=False)
    fig = px.bar(chart, x="model", y=metric, text=chart[metric].map(lambda x: f"{x:.4f}"))
    fig.update_traces(marker_color="#36b8c5", textposition="outside", cliponaxis=False)
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", yaxis_title=metric.replace("_", " ").title(),
                      xaxis_title="", margin=dict(t=25,b=20,l=10,r=10))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Detailed model results")
    display = comp.copy()
    for col in ["val_macro_f1", "test_macro_f1", "test_macro_f1_std", "test_balanced_acc"]:
        if col in display:
            display[col] = display[col].map(lambda x: f"{x:.4f}")
    for col in ["train_time_s", "inference_time_s", "feature_extraction_time_s"]:
        if col in display:
            display[col] = display[col].map(lambda x: f"{x:.3f}")
    st.dataframe(display, use_container_width=True, hide_index=True)

    if class_metrics is not None:
        section_title("Per-class performance", "F1-score by model and customer class")
        model_options = class_metrics["model"].dropna().unique().tolist()
        selected_model = st.selectbox("Choose model", model_options,
                                      index=model_options.index("XGBoost + DTW")
                                      if "XGBoost + DTW" in model_options else 0)
        subset = class_metrics[class_metrics["model"] == selected_model]
        fig = px.bar(subset, x="class", y="f1", color="class", text=subset["f1"].map(lambda x:f"{x:.3f}"))
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", showlegend=False,
                          xaxis_title="", yaxis_title="F1-score", yaxis_range=[0,1])
        st.plotly_chart(fig, use_container_width=True)

    st.caption("Macro-F1 gives equal weight to each class, making it useful when class frequencies are unequal.")


# ----------------------------- DTW ANALYSIS -----------------------------
elif page == "DTW Analysis":
    section_title("DTW Behavioural Analysis",
                  "Investigate the impact of sequence length, prototype count, warping radius and label threshold.")

    settings = require_data(dtw_settings, "robustness_dtw_settings.csv")
    thresholds_df = require_data(thresholds, "robustness_label_threshold.csv")

    st.subheader("DTW parameter sensitivity")
    fig = px.bar(settings, x=settings.index.astype(str), y="diff_macro_f1",
                 hover_data=["weeks", "k", "radius", "xgb_dtw_macro_f1", "dtw_extraction_s"],
                 labels={"x": "Configuration", "diff_macro_f1": "Macro-F1 difference"})
    fig.add_hline(y=0, line_dash="dash", line_color="#f0b35a")
    fig.update_traces(marker_color="#36b8c5")
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=20,b=15))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Difference = XGBoost + DTW Macro-F1 minus conventional XGBoost Macro-F1. Values above zero favour DTW.")

    show_settings = settings.copy()
    st.dataframe(show_settings.round(4), use_container_width=True, hide_index=True)

    st.subheader("Inactivity threshold sensitivity")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=thresholds_df["active_threshold_A"],
                             y=thresholds_df["xgb_macro_f1"], mode="lines+markers",
                             name="XGBoost"))
    fig.add_trace(go.Scatter(x=thresholds_df["active_threshold_A"],
                             y=thresholds_df["xgb_dtw_macro_f1"], mode="lines+markers",
                             name="XGBoost + DTW"))
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", xaxis_title="Active threshold A",
                      yaxis_title="Test Macro-F1", yaxis=dict(range=[0,1]))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(thresholds_df.round(4), use_container_width=True, hide_index=True)

    if importance is not None:
        st.subheader("DTW model feature importance")
        top = importance.sort_values("importance", ascending=False).head(12).sort_values("importance")
        top["Feature type"] = top["is_dtw"].map({True: "DTW feature", False: "Conventional feature"})
        fig = px.bar(top, x="importance", y="feature", color="Feature type", orientation="h",
                     color_discrete_sequence=["#36b8c5", "#6587b5"])
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", xaxis_title="Feature importance",
                          yaxis_title="", margin=dict(l=10,r=15,t=15,b=15))
        st.plotly_chart(fig, use_container_width=True)


# ---------------------------- CUSTOMER INSIGHTS ----------------------------
elif page == "Customer Insights":
    pred = require_data(predictions, "test_predictions.csv")
    section_title("Customer Insights", "Descriptive analysis of the held-out test predictions. No new predictions are generated on this page.")

    label_names = {0: "Active", 1: "At-risk", 2: "Inactive"}
    if "label" in pred:
        actual = pred["label"].map(label_names).fillna(pred["label"].astype(str))
        counts = actual.value_counts().reindex(["Active", "At-risk", "Inactive"]).dropna()
        c1, c2 = st.columns(2)
        c1.metric("Test customer snapshots", f"{len(pred):,}")
        c2.metric("Customer classes", "3")
        fig = px.bar(x=counts.index, y=counts.values, text=counts.values,
                     labels={"x": "Actual class", "y": "Test observations"})
        fig.update_traces(marker_color="#36b8c5", textposition="outside")
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", xaxis_title="", yaxis_title="Count")
        st.plotly_chart(fig, use_container_width=True)

    if "recency_days" in pred and "label" in pred:
        st.subheader("Recency distribution by actual class")
        plot_df = pred[["recency_days", "label"]].copy()
        plot_df["Actual class"] = plot_df["label"].map(label_names)
        fig = px.box(plot_df, x="Actual class", y="recency_days", color="Actual class",
                     category_orders={"Actual class": ["Active", "At-risk", "Inactive"]},
                     points=False)
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", showlegend=False,
                          xaxis_title="", yaxis_title="Recency (days)")
        st.plotly_chart(fig, use_container_width=True)

    st.info("This page summarises the saved test dataset. It does not expose customer identifiers or act as a live customer scoring tool.")


# ---------------------------- METHODOLOGY ----------------------------
elif page == "Project Methodology":
    section_title("Project Methodology", "A concise guide to the experiment represented in this dashboard.")
    st.markdown("### Research objective")
    st.write("Evaluate whether Dynamic Time Warping behavioural sequence features improve three-class customer inactivity prediction compared with conventional customer-level features.")
    st.markdown("### Target definition")
    st.write("""
    - **Active:** at least two orders in the following 90-day period.
    - **At-risk:** exactly one order in the following 90-day period.
    - **Inactive:** no orders in the following 90-day period.
    """)
    st.markdown("### Conventional behavioural features")
    st.write("Recency, tenure, frequency, monetary value, order-value statistics, inter-order gaps, recent order and spend windows, product diversity and geography.")
    st.markdown("### DTW representation")
    st.write("Weekly order-count sequences are compared with learned DTW prototypes and reference patterns. Distances are added to the conventional feature set.")
    st.markdown("### Evaluation")
    st.write("Models are evaluated using chronological train, validation and test partitions. Macro-F1 and balanced accuracy are reported alongside per-class metrics and robustness checks.")
    st.markdown("### Research interpretation")
    st.markdown(
        '<div class="note">The results show that DTW features can contribute useful behavioural signals, '
        'but the supplied baseline experiment does not demonstrate a consistent improvement in overall test Macro-F1. '
        'This dashboard reports experimental evidence rather than claiming a guaranteed churn prediction benefit.</div>',
        unsafe_allow_html=True,
    )

st.sidebar.divider()
st.sidebar.caption("Built with Streamlit • Plotly • Pandas")
