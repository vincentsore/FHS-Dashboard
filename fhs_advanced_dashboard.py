
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="FHS Data Analytics Dashboard",
    page_icon="",
    layout="wide"
)

st.title(" Framingham Heart Study Dashboard")
st.caption("Exploratory analysis of cardiovascular risk factors and health outcomes")

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

uploaded_file = st.sidebar.file_uploader(
    "Upload FHS dataset (CSV)",
    type=["csv"]
)

if uploaded_file is not None:
    df = load_data(uploaded_file)
else:
    possible_paths = [
        Path("data/fhs_full.csv"),
        Path("fhs_full.csv"),
        Path(r"C:\Users\sorev\Desktop\WAB 2415\data\fhs_full.csv")
    ]

    dataset_path = next((p for p in possible_paths if p.exists()), None)

    if dataset_path:
        df = load_data(dataset_path)
    else:
        st.info("Please upload your fhs_full.csv file using the sidebar.")
        st.stop()

# --------------------------------------------------
# 3. DATA PREPARATION
# --------------------------------------------------

df.columns = df.columns.str.strip()

st.sidebar.success(f"Dataset loaded: {df.shape[0]:,} records")

# Convert numeric columns where possible
for col in df.columns:
    if col not in ["randid"]:
        df[col] = pd.to_numeric(df[col], errors="ignore")

# Helper function
def available(col):
    return col in df.columns

def numeric_columns():
    return df.select_dtypes(include=np.number).columns.tolist()

def event_rate(col):
    if available(col):
        values = pd.to_numeric(df[col], errors="coerce")
        return values.mean() * 100
    return None

# --------------------------------------------------
# 4. SIDEBAR NAVIGATION
# --------------------------------------------------

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Executive Overview",
        "Demographic Analysis",
        "Cardiovascular Outcomes",
        "Risk Factor Analysis",
        "Examination Trends",
        "Survival Analysis",
        "Data Quality"
    ]
)

# --------------------------------------------------
# 5. EXECUTIVE OVERVIEW
# --------------------------------------------------

if page == "Executive Overview":

    st.header("Executive Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Participants", f"{len(df):,}")
    col2.metric("Total Variables", f"{df.shape[1]:,}")
    col3.metric("Missing Values", f"{df.isna().sum().sum():,}")
    col4.metric("Duplicate Records", f"{df.duplicated().sum():,}")

    st.divider()

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Variable Summary")

    summary = df.describe(include="all").T
    st.dataframe(summary, use_container_width=True)

    st.subheader("Missing Values by Variable")

    missing = df.isnull().sum().reset_index()
    missing.columns = ["Variable", "Missing Values"]
    missing = missing[missing["Missing Values"] > 0]

    if not missing.empty:
        fig = px.bar(
            missing,
            x="Variable",
            y="Missing Values",
            title="Missing Values Across Variables"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.success("No missing values found.")

# --------------------------------------------------
# 6. DEMOGRAPHIC ANALYSIS
# --------------------------------------------------

elif page == "Demographic Analysis":

    st.header("Demographic Analysis")

    if available("sex1"):
        sex_counts = df["sex1"].value_counts(dropna=False).reset_index()
        sex_counts.columns = ["Sex", "Participants"]

        fig = px.pie(
            sex_counts,
            names="Sex",
            values="Participants",
            title="Participant Distribution by Sex"
        )
        st.plotly_chart(fig, use_container_width=True)

    if available("age1"):
        fig = px.histogram(
            df,
            x="age1",
            nbins=30,
            title="Age Distribution",
            marginal="box"
        )
        st.plotly_chart(fig, use_container_width=True)

        st.write("Age statistics")
        st.dataframe(df["age1"].describe().to_frame())

    else:
        st.warning("The age1 variable is not available.")

# --------------------------------------------------
# 7. CARDIOVASCULAR OUTCOMES
# --------------------------------------------------

elif page == "Cardiovascular Outcomes":

    st.header("Cardiovascular Outcomes")

    outcome_variables = [
        "death",
        "stroke",
        "cvd",
        "prevchd1",
        "prevmi1"
    ]

    available_outcomes = [
        col for col in outcome_variables if available(col)
    ]

    if available_outcomes:

        results = []

        for col in available_outcomes:
            values = pd.to_numeric(df[col], errors="coerce")
            results.append({
                "Outcome": col,
                "Cases": int(values.sum()),
                "Prevalence (%)": round(values.mean() * 100, 2)
            })

        outcome_df = pd.DataFrame(results)

        st.dataframe(outcome_df, use_container_width=True)

        fig = px.bar(
            outcome_df,
            x="Outcome",
            y="Prevalence (%)",
            title="Cardiovascular Outcome Prevalence",
            text="Prevalence (%)"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("No recognized outcome variables found.")

# --------------------------------------------------
# 8. RISK FACTOR ANALYSIS
# --------------------------------------------------

elif page == "Risk Factor Analysis":

    st.header("Risk Factor Analysis")

    risk_variables = [
        "totchol1",
        "hdlc3",
        "ldlc3",
        "sysbp1",
        "diabp1",
        "bmi1",
        "cigpday1",
        "age1"
    ]

    available_risks = [
        col for col in risk_variables if available(col)
    ]

    if available_risks:

        selected_variable = st.selectbox(
            "Select a risk factor",
            available_risks
        )

        fig = px.histogram(
            df,
            x=selected_variable,
            nbins=30,
            marginal="box",
            title=f"Distribution of {selected_variable}"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Descriptive Statistics")
        st.dataframe(
            df[selected_variable].describe().to_frame()
        )

    else:
        st.warning("No recognized risk factor variables found.")

    st.divider()

    st.subheader("Correlation Analysis")

    numeric_df = df.select_dtypes(include=np.number)

    if numeric_df.shape[1] >= 2:

        corr = numeric_df.corr()

        fig = px.imshow(
            corr,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            title="Correlation Matrix"
        )

        st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# 9. EXAMINATION TRENDS
# --------------------------------------------------

elif page == "Examination Trends":

    st.header("Examination Trends")

    trend_variables = [
        col for col in df.columns
        if any(term in col.lower() for term in [
            "age", "bmi", "chol", "bp", "glucose"
        ])
    ]

    if trend_variables:

        selected_variable = st.selectbox(
            "Select variable to examine",
            trend_variables
        )

        st.write(f"Analysis of {selected_variable}")

        fig = px.histogram(
            df,
            x=selected_variable,
            nbins=30,
            title=f"Distribution of {selected_variable}"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("No examination variables were identified.")

# --------------------------------------------------
# 10. SURVIVAL ANALYSIS
# --------------------------------------------------

elif page == "Survival Analysis":

    st.header("Survival Analysis")

    st.write(
        "Explore time-to-event data using Kaplan-Meier survival estimates."
    )

    try:
        from lifelines import KaplanMeierFitter

        duration_col = st.selectbox(
            "Select survival time variable",
            [
                col for col in ["timecvd", "timedth"]
                if available(col)
            ] or numeric_columns()
        )

        event_col = st.selectbox(
            "Select event indicator",
            [
                col for col in ["cvd", "death", "stroke"]
                if available(col)
            ] or numeric_columns()
        )

        survival_data = df[[duration_col, event_col]].copy()
        survival_data[duration_col] = pd.to_numeric(
            survival_data[duration_col], errors="coerce"
        )
        survival_data[event_col] = pd.to_numeric(
            survival_data[event_col], errors="coerce"
        )

        survival_data = survival_data.dropna()
        survival_data = survival_data[
            survival_data[duration_col] >= 0
        ]

        if survival_data.empty:
            st.warning("No valid survival observations available.")
        else:
            kmf = KaplanMeierFitter()

            kmf.fit(
                durations=survival_data[duration_col],
                event_observed=survival_data[event_col]
            )

            survival = kmf.survival_function_.reset_index()
            survival.columns = ["Time", "Survival Probability"]

            fig = px.line(
                survival,
                x="Time",
                y="Survival Probability",
                title="Kaplan-Meier Survival Curve"
            )

            fig.update_yaxes(range=[0, 1])
            st.plotly_chart(fig, use_container_width=True)

            st.metric(
                "Median Survival Time",
                f"{kmf.median_survival_time_:.2f}"
                if np.isfinite(kmf.median_survival_time_)
                else "Not reached"
            )

    except ImportError:
        st.error(
            "Lifelines is not installed. Run: "
            "python -m pip install lifelines"
        )

    except Exception as e:
        st.warning(f"Survival analysis could not be completed: {e}")

# --------------------------------------------------
# 11. DATA QUALITY
# --------------------------------------------------

elif page == "Data Quality":

    st.header("Data Quality Assessment")

    total_cells = df.size
    missing_cells = int(df.isnull().sum().sum())

    missing_percentage = (
        missing_cells / total_cells * 100
        if total_cells > 0 else 0
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Missing Cells", f"{missing_cells:,}")
    col2.metric("Missing Data (%)", f"{missing_percentage:.2f}%")
    col3.metric("Duplicate Rows", f"{df.duplicated().sum():,}")

    st.subheader("Missing Values Report")

    quality = pd.DataFrame({
        "Variable": df.columns,
        "Missing Values": df.isnull().sum().values,
        "Missing (%)": (
            df.isnull().mean().values * 100
        ).round(2),
        "Data Type": df.dtypes.astype(str).values
    })

    quality = quality.sort_values(
        "Missing (%)", ascending=False
    )

    st.dataframe(quality, use_container_width=True)

    st.subheader("Download Cleaned Dataset")

    cleaned_df = df.drop_duplicates()

    csv = cleaned_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Dataset CSV",
        data=csv,
        file_name="fhs_cleaned.csv",
        mime="text/csv"
    )

# --------------------------------------------------
# 12. FOOTER
# --------------------------------------------------

st.sidebar.divider()
st.sidebar.caption("FHS Data Analytics Project")
st.sidebar.caption("Python | Streamlit | Pandas | Plotly")
