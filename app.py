import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from cardio_dashboard.data import (
    DATA_PATH,
    FEATURES,
    TARGET,
    load_dataset,
    prepare_prediction_data,
)
from cardio_dashboard.model import train_model


st.set_page_config(
    page_title="CardioLens | Cardiovascular Data Explorer",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLORS = {
    "navy": "#10243A",
    "blue": "#277DA1",
    "teal": "#43AA8B",
    "coral": "#F06C5B",
    "muted": "#718096",
    "grid": "#E8EDF2",
    "background": "#F5F8FB",
}

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #F5F8FB; color: #10243A; }
    h1, h2, h3 { font-family: 'Manrope', sans-serif; color: #10243A; }
    [data-testid="stSidebar"] { background: #10243A; }
    [data-testid="stSidebar"] * { color: #F5F8FB; }
    .hero {
        padding: 2rem 2.2rem; border-radius: 22px; color: white;
        background: linear-gradient(120deg, #10243A 0%, #1D526B 65%, #277DA1 100%);
        margin: 0.3rem 0 1.5rem 0;
    }
    .hero h1 { color: white; font-size: 2.35rem; margin: .15rem 0 .45rem 0; }
    .hero p { color: #D7E8F0; font-size: 1.04rem; max-width: 760px; margin: 0; }
    .eyebrow { color: #92D7C2; font-size: .75rem; font-weight: 700; letter-spacing: .13em; }
    .section-note { color: #718096; font-size: .92rem; margin-top: -.5rem; }
    .metric-card {
        background: white; border: 1px solid #E8EDF2; border-radius: 16px;
        padding: 1.1rem 1.25rem; min-height: 112px;
    }
    .metric-label { color: #718096; font-size: .82rem; font-weight: 600; }
    .metric-value { color: #10243A; font: 800 1.75rem 'Manrope', sans-serif; margin-top: .35rem; }
    .metric-hint { color: #718096; font-size: .76rem; margin-top: .15rem; }
    .notice {
        background: #FFF7E8; border-left: 4px solid #E8A838; border-radius: 8px;
        padding: .85rem 1rem; color: #684D1B; font-size: .88rem;
    }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #E8EDF2; border-radius: 16px;
        padding: 1rem 1.2rem;
    }
    div[data-testid="stMetricLabel"] p { color: #718096; }
    div[data-testid="stMetricValue"] { color: #10243A; }
    .stTabs [data-baseweb="tab-list"] { gap: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading and validating the dataset…")
def get_data() -> pd.DataFrame:
    return load_dataset(DATA_PATH)


@st.cache_resource(show_spinner="Training and evaluating the model…")
def get_model(frame: pd.DataFrame):
    return train_model(frame)


def plotly_layout(fig, height: int = 330):
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=35, b=12),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="DM Sans, sans-serif", color=COLORS["navy"]),
        title_font=dict(family="Manrope, sans-serif", size=16),
        legend_title_text="",
    )
    fig.update_xaxes(showgrid=False, linecolor=COLORS["grid"])
    fig.update_yaxes(gridcolor=COLORS["grid"], zeroline=False)
    return fig


def metric_card(label: str, value: str, hint: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
          <div class="metric-label">{label}</div>
          <div class="metric-value">{value}</div>
          <div class="metric-hint">{hint}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview(frame: pd.DataFrame) -> None:
    cases = int(frame[TARGET].sum())
    positive_rate = cases / len(frame)
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">DATA • ANALYSIS • MACHINE LEARNING</div>
          <h1>Understand the patterns.<br>Explore the data.</h1>
          <p>An interactive, reproducible look at cardiovascular health indicators
          in a public dataset of patient examinations.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cards = st.columns(4)
    with cards[0]:
        metric_card("VALID RECORDS", f"{len(frame):,}", "after quality checks")
    with cards[1]:
        metric_card("POSITIVE LABELS", f"{cases:,}", "cardio = 1 in the source data")
    with cards[2]:
        metric_card("LABEL SHARE", f"{positive_rate:.1%}", "not a population prevalence")
    with cards[3]:
        metric_card("MODEL FEATURES", str(len(FEATURES)), "used for training and prediction")

    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns([1.05, 1])
    with left:
        st.subheader("Label distribution")
        counts = frame[TARGET].value_counts().reindex([0, 1], fill_value=0)
        fig = go.Figure(
            go.Bar(
                x=["No cardiovascular disease", "Cardiovascular disease"],
                y=counts.values,
                marker_color=[COLORS["blue"], COLORS["coral"]],
                text=[f"{value:,}" for value in counts.values],
                textposition="outside",
                hovertemplate="%{x}<br>%{y:,} records<extra></extra>",
            )
        )
        fig.update_layout(yaxis_title="Records", xaxis_title="")
        st.plotly_chart(plotly_layout(fig), use_container_width=True)
    with right:
        st.subheader("Age profile")
        age_data = frame.assign(
            age_group=pd.cut(
                frame["age_years"],
                bins=[18, 35, 45, 55, 65, 75, 120],
                labels=["18–34", "35–44", "45–54", "55–64", "65–74", "75+"],
                right=False,
            )
        )
        age_summary = (
            age_data.groupby("age_group", observed=False)[TARGET]
            .agg(["mean", "count"])
            .reset_index()
        )
        age_summary["share"] = age_summary["mean"] * 100
        fig = px.bar(
            age_summary,
            x="age_group",
            y="share",
            color_discrete_sequence=[COLORS["teal"]],
            labels={"age_group": "Age (years)", "share": "Positive-label share (%)"},
            hover_data={"count": ":,", "share": ":.1f"},
        )
        st.plotly_chart(plotly_layout(fig), use_container_width=True)

    st.markdown(
        '<div class="notice"><strong>Important:</strong> This is an educational '
        'dataset project, not a medical tool. Dataset labels and model scores '
        'must not be used for diagnosis, treatment, or clinical decisions.</div>',
        unsafe_allow_html=True,
    )


def render_explorer(frame: pd.DataFrame) -> None:
    st.title("Explore the dataset")
    st.markdown(
        '<p class="section-note">Filter records and inspect how features vary in this dataset.</p>',
        unsafe_allow_html=True,
    )
    age_min = int(np.floor(frame["age_years"].min()))
    age_max = int(np.ceil(frame["age_years"].max()))
    age_range = st.slider("Age range (years)", age_min, age_max, (age_min, age_max))
    outcome = st.selectbox(
        "Label filter",
        options=["All records", "No cardiovascular disease", "Cardiovascular disease"],
    )
    filtered = frame[frame["age_years"].between(age_range[0], age_range[1])]
    if outcome != "All records":
        filtered = filtered[filtered[TARGET] == (1 if outcome.startswith("Cardio") else 0)]
    if filtered.empty:
        st.info("No records match those filters. Widen the age range or change the label.")
        return

    st.caption(f"Showing **{len(filtered):,}** of {len(frame):,} validated records.")
    chart_one, chart_two = st.columns(2)
    with chart_one:
        st.subheader("Age and systolic pressure")
        plot_data = filtered.sample(min(2500, len(filtered)), random_state=42)
        fig = px.scatter(
            plot_data,
            x="age_years",
            y="ap_hi",
            color=TARGET,
            color_discrete_map={0: COLORS["blue"], 1: COLORS["coral"]},
            opacity=0.48,
            labels={
                "age_years": "Age (years)",
                "ap_hi": "Systolic pressure (mmHg)",
                TARGET: "Source label",
            },
            hover_data=["cholesterol", "gluc"],
        )
        st.plotly_chart(plotly_layout(fig, 380), use_container_width=True)
    with chart_two:
        st.subheader("Feature relationships")
        correlation_features = ["age_years", "bmi", "ap_hi", "ap_lo", "cholesterol", "gluc"]
        corr = filtered[correlation_features + [TARGET]].corr(numeric_only=True)
        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale=["#E7F2F5", "#277DA1", "#10243A"],
            zmin=-1,
            zmax=1,
            aspect="auto",
        )
        st.plotly_chart(plotly_layout(fig, 380), use_container_width=True)

    with st.expander("Preview records"):
        preview_cols = [
            "age_years", "gender", "height", "weight", "bmi", "ap_hi", "ap_lo",
            "cholesterol", "gluc", "smoke", "alco", "active", TARGET,
        ]
        st.dataframe(
            filtered[preview_cols].head(100).round({"age_years": 1, "bmi": 1}),
            use_container_width=True,
            hide_index=True,
        )


def render_model_lab(frame: pd.DataFrame) -> None:
    st.title("Model & predictions")
    st.markdown(
        '<p class="section-note">The classifier is evaluated on held-out records, '
        'then trained on the full labeled dataset for batch predictions.</p>',
        unsafe_allow_html=True,
    )
    trained = get_model(frame)
    predictions = trained.evaluation_model.predict(trained.x_test)
    scores = trained.evaluation_model.predict_proba(trained.x_test)[:, 1]
    y_test = trained.y_test
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    auc = roc_auc_score(y_test, scores)

    st.subheader("Held-out evaluation")
    st.caption("Stratified 80/20 split · fixed random seed · Extra Trees classifier")
    metric_cols = st.columns(4)
    for column, label, value, hint in zip(
        metric_cols,
        ["ACCURACY", "PRECISION", "RECALL", "ROC AUC"],
        [accuracy, precision, recall, auc],
        ["test-set score", "positive-label precision", "positive-label recall", "ranking score"],
    ):
        with column:
            metric_card(label, f"{value:.3f}", hint)

    roc_column, matrix_column = st.columns(2)
    with roc_column:
        st.subheader("ROC curve")
        fpr, tpr, _ = roc_curve(y_test, scores)
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Model (AUC {auc:.3f})",
                       line=dict(color=COLORS["blue"], width=3))
        )
        fig.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random baseline",
                       line=dict(color="#AAB6C2", dash="dash"))
        )
        fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate")
        st.plotly_chart(plotly_layout(fig, 330), use_container_width=True)
    with matrix_column:
        st.subheader("Confusion matrix")
        matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
        fig = px.imshow(
            matrix,
            text_auto=True,
            x=["Predicted 0", "Predicted 1"],
            y=["Actual 0", "Actual 1"],
            color_continuous_scale=["#E7F2F5", "#277DA1"],
            labels={"x": "", "y": "", "color": "Records"},
        )
        st.plotly_chart(plotly_layout(fig, 330), use_container_width=True)

    importance = pd.DataFrame(
        {"feature": FEATURES, "importance": trained.model.feature_importances_}
    ).sort_values("importance", ascending=True)
    fig = px.bar(
        importance,
        x="importance",
        y="feature",
        orientation="h",
        color_discrete_sequence=[COLORS["teal"]],
        labels={"importance": "Relative model importance", "feature": ""},
    )
    st.subheader("Feature importance")
    st.plotly_chart(plotly_layout(fig, 350), use_container_width=True)
    st.caption(
        "Feature importance describes how this model used its inputs; it does not "
        "show causation or clinical importance."
    )

    st.divider()
    st.subheader("Predict from a CSV file")
    st.markdown(
        "Upload real records as a CSV. The model accepts the original Kaggle "
        "columns or model-ready feature columns. "
        "An existing `cardio` column is ignored during prediction."
    )
    template = pd.DataFrame(
        columns=[
            "id", "age", "gender", "height", "weight", "ap_hi", "ap_lo",
            "cholesterol", "gluc", "smoke", "alco", "active",
        ]
    )
    st.download_button(
        "Download CSV template",
        template.to_csv(index=False),
        file_name="cardio_prediction_template.csv",
        mime="text/csv",
    )
    st.caption(
        "Original format: `age` in days, height in cm, weight in kg. "
        "Model-ready format: `age_years` and `bmi`. Include gender, blood "
        "pressure, cholesterol, glucose, smoking, alcohol, and activity fields."
    )
    uploaded_file = st.file_uploader("Upload records", type=["csv"])
    st.markdown(
        '<div class="notice">This classifier learns the source dataset labels. '
        'Its output is a research/learning result, not a medical diagnosis or '
        'clinical risk assessment.</div>',
        unsafe_allow_html=True,
    )
    if uploaded_file is not None:
        try:
            uploaded_records = pd.read_csv(uploaded_file, sep=None, engine="python")
            prediction_features, record_ids, rejected_count = prepare_prediction_data(
                uploaded_records
            )
        except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
            st.error(f"Could not use this CSV: {error}")
        else:
            if rejected_count:
                st.warning(
                    f"{rejected_count:,} rows were excluded because they contain "
                    "missing values or measurements outside the validated ranges."
                )
            predicted_labels = trained.model.predict(prediction_features)
            class_scores = trained.model.predict_proba(prediction_features)[:, 1]
            results = pd.DataFrame(
                {
                    "id": record_ids,
                    "predicted_cardio": predicted_labels.astype(int),
                    "class_1_model_score": class_scores.round(4),
                }
            )
            st.success(f"Predictions ready for {len(results):,} records.")
            st.dataframe(results.head(100), use_container_width=True, hide_index=True)
            st.download_button(
                "Download predictions",
                results.to_csv(index=False),
                file_name="cardio_predictions.csv",
                mime="text/csv",
            )


try:
    data = get_data()
except (OSError, ValueError, pd.errors.ParserError) as error:
    st.error(f"Could not load the project dataset: {error}")
    st.info("Confirm that data/cardio_train.csv exists and follows the Kaggle CSV format.")
    st.stop()

with st.sidebar:
    st.markdown("## 🫀 CardioLens")
    st.caption("Cardiovascular data explorer")
    page = st.radio(
        "Navigate",
        ["Overview", "Explore data", "Model & predictions"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption(f"{len(data):,} validated records")
    st.caption("Source · Kaggle / sulianova")
    st.markdown(
        "[Open dataset on Kaggle](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset)"
    )

if page == "Overview":
    render_overview(data)
elif page == "Explore data":
    render_explorer(data)
else:
    render_model_lab(data)
