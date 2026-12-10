
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="FHS Risk Intelligence",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #F4F7FB;
}
[data-testid="stSidebar"] {
    background-color: #10243A;
}
[data-testid="stSidebar"] * {
    color: white !important;
}
.metric-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #E3EAF2;
}
.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #10243A;
}
.subtitle {
    color: #64748B;
    font-size: 15px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# DATA LOADING
# ==========================================

DATA_PATH = Path(__file__).parent / "fhs_full.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

if not DATA_PATH.exists():
    st.error("Dataset not found. Place fhs_full.csv beside this Python file.")
    st.stop()

df = load_data()
df.columns = df.columns.str.strip()

# Convert likely numeric columns safely
for col in df.columns:
    if col.lower() != "randid":
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() > 0:
            df[col] = converted

# ==========================================
# VARIABLE DEFINITIONS
# ==========================================

risk_variables = {
    "Total Cholesterol": "totchol1",
    "HDL Cholesterol": "hdlc3",
    "LDL Cholesterol": "ldlc3",
    "Systolic BP": "sysbp1",
    "Diastolic BP": "diabp1",
    "BMI": "bmi1",
    "Cigarettes Per Day": "cigpday1",
    "Age": "age1"
}

outcome_variables = {
    "Cardiovascular Disease": "cvd",
    "Stroke": "stroke",
    "Death": "death",
    "Previous CHD": "prevchd1",
    "Previous MI": "prevmi1"
}

def available(col):
    return col in df.columns

def numeric_data(columns):
    return [
        c for c in columns
        if available(c) and pd.api.types.is_numeric_dtype(df[c])
    ]

def binary_rate(col):
    if not available(col):
        return None

    values = df[col].dropna()
    if values.empty:
        return None

    unique = set(values.unique())
    if not unique.issubset({0, 1}):
        return None

    return values.mean() * 100

def show_metric(label, value, suffix=""):
    st.metric(label, value)

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("❤️ FHS INTELLIGENCE")
st.sidebar.caption("Cardiovascular Analytics Platform")

pages = [
    "Executive Intelligence",
    "Population Insights",
    "Risk Factor Intelligence",
    "Cardiovascular Outcomes",
    "Risk Relationships",
    "Statistical Analysis",
    "Data Quality",
    "Data Explorer"
]

page = st.sidebar.radio("NAVIGATION", pages)

st.sidebar.divider()

st.sidebar.subheader("Analysis Filters")

if available("age1"):
    age_min = int(df["age1"].min())
    age_max = int(df["age1"].max())

    age_range = st.sidebar.slider(
        "Age range",
        age_min,
        age_max,
        (age_min, age_max)
    )
else:
    age_range = None

if available("sex1"):
    sex_values = sorted(df["sex1"].dropna().unique().tolist())
    selected_sex = st.sidebar.multiselect(
        "Sex code",
        sex_values,
        default=sex_values
    )
else:
    selected_sex = None

filtered = df.copy()

if age_range is not None:
    filtered = filtered[
        filtered["age1"].between(age_range[0], age_range[1])
    ]

if selected_sex is not None:
    filtered = filtered[filtered["sex1"].isin(selected_sex)]

st.sidebar.caption(f"Records in current selection: {len(filtered):,}")

# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">FHS Cardiovascular Risk Intelligence</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Exploring population characteristics, '
    'clinical risk factors and cardiovascular outcomes</div>',
    unsafe_allow_html=True
)

st.divider()

# ==========================================
# PAGE 1: EXECUTIVE INTELLIGENCE
# ==========================================

if page == "Executive Intelligence":

    st.header("Executive Overview")

    total = len(filtered)
    missing = filtered.isna().sum().sum()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Participants", f"{total:,}")
    c2.metric("Variables", f"{filtered.shape[1]:,}")
    c3.metric("Missing Cells", f"{missing:,}")
    c4.metric(
        "Data Completeness",
        f"{100 * (1 - missing / max(filtered.size, 1)):.1f}%"
    )

    st.subheader("Cardiovascular Outcome Indicators")

    cols = st.columns(3)

    for i, (name, col) in enumerate(
        list(outcome_variables.items())[:3]
    ):
        rate = binary_rate(col)
        with cols[i]:
            if rate is not None:
                st.metric(f"{name} prevalence", f"{rate:.2f}%")
            else:
                st.metric(name, "Check coding")

    st.subheader("Population Age Distribution")

    if available("age1"):
        fig = px.histogram(
            filtered,
            x="age1",
            nbins=25,
            title="Distribution of participant ages",
            color_discrete_sequence=["#176B87"]
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Available Risk Factors")

    available_risks = [
        name for name, col in risk_variables.items()
        if available(col)
    ]

    st.write(available_risks)

# ==========================================
# PAGE 2: POPULATION INSIGHTS
# ==========================================

elif page == "Population Insights":

    st.header("Population Insights")

    c1, c2 = st.columns(2)

    with c1:
        if available("age1"):
            fig = px.histogram(
                filtered,
                x="age1",
                nbins=30,
                title="Age Distribution",
                color_discrete_sequence=["#176B87"]
            )
            st.plotly_chart(fig, use_container_width=True)

    with c2:
        if available("sex1"):
            sex_counts = filtered["sex1"].value_counts().reset_index()
            sex_counts.columns = ["Sex Code", "Participants"]

            fig = px.pie(
                sex_counts,
                names="Sex Code",
                values="Participants",
                title="Participant Distribution by Sex Code",
                hole=0.45
            )
            st.plotly_chart(fig, use_container_width=True)

    if available("age1") and available("sex1"):
        fig = px.box(
            filtered,
            x="sex1",
            y="age1",
            title="Age Distribution by Sex Code"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.info("Sex codes are displayed as recorded. Confirm their meanings using the dataset codebook.")

# ==========================================
# PAGE 3: RISK FACTOR INTELLIGENCE
# ==========================================

elif page == "Risk Factor Intelligence":

    st.header("Clinical Risk Factor Intelligence")

    selected_risk = st.selectbox(
        "Choose a clinical variable",
        [
            name for name, col in risk_variables.items()
            if available(col)
        ]
    )

    col = risk_variables[selected_risk]

    c1, c2, c3 = st.columns(3)

    c1.metric("Mean", f"{filtered[col].mean():.2f}")
    c2.metric("Median", f"{filtered[col].median():.2f}")
    c3.metric("Standard Deviation", f"{filtered[col].std():.2f}")

    fig = px.histogram(
        filtered,
        x=col,
        nbins=30,
        title=f"{selected_risk} Distribution",
        marginal="box",
        color_discrete_sequence=["#176B87"]
    )

    st.plotly_chart(fig, use_container_width=True)

    if available("age1") and col != "age1":
        fig = px.scatter(
            filtered,
            x="age1",
            y=col,
            trendline="ols",
            title=f"{selected_risk} against Age",
            opacity=0.55
        )
        st.plotly_chart(fig, use_container_width=True)

# ==========================================
# PAGE 4: CARDIOVASCULAR OUTCOMES
# ==========================================

elif page == "Cardiovascular Outcomes":

    st.header("Cardiovascular Outcomes")

    available_outcomes = [
        (name, col)
        for name, col in outcome_variables.items()
        if available(col)
    ]

    if available_outcomes:

        results = []

        for name, col in available_outcomes:
            rate = binary_rate(col)

            results.append({
                "Outcome": name,
                "Cases": int(filtered[col].eq(1).sum()),
                "Prevalence (%)": rate
            })

        outcome_df = pd.DataFrame(results)

        st.dataframe(
            outcome_df,
            use_container_width=True,
            hide_index=True
        )

        chart_data = outcome_df.dropna(
            subset=["Prevalence (%)"]
        )

        if not chart_data.empty:
            fig = px.bar(
                chart_data,
                x="Outcome",
                y="Prevalence (%)",
                title="Prevalence of Recorded Binary Outcomes",
                text_auto=".2f",
                color="Outcome"
            )
            st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("No recognized cardiovascular outcome columns found.")

    st.caption(
        "Prevalence is calculated only when the observed values are coded 0 and 1. "
        "Previous conditions are not necessarily new or incident events."
    )

# ==========================================
# PAGE 5: RISK RELATIONSHIPS
# ==========================================

elif page == "Risk Relationships":

    st.header("Risk Factor Relationships")

    variables = numeric_data([
        col for col in risk_variables.values()
    ])

    if len(variables) >= 2:

        corr = filtered[variables].corr()

        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Clinical Variable Correlation Matrix"
        )

        st.plotly_chart(fig, use_container_width=True)

        x = st.selectbox("X-axis variable", variables)
        y = st.selectbox(
            "Y-axis variable",
            [v for v in variables if v != x]
        )

        fig = px.scatter(
            filtered,
            x=x,
            y=y,
            trendline="ols",
            opacity=0.5,
            title=f"{y} versus {x}"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("Not enough numeric risk factor columns are available.")

# ==========================================
# PAGE 6: STATISTICAL ANALYSIS
# ==========================================

elif page == "Statistical Analysis":

    st.header("Statistical Analysis")

    variables = numeric_data(filtered.columns.tolist())

    if variables:

        variable = st.selectbox(
            "Select variable for descriptive analysis",
            variables
        )

        series = filtered[variable].dropna()

        stats = pd.DataFrame({
            "Statistic": [
                "Count",
                "Mean",
                "Median",
                "Standard Deviation",
                "Minimum",
                "Maximum",
                "Skewness",
                "Kurtosis"
            ],
            "Value": [
                series.count(),
                series.mean(),
                series.median(),
                series.std(),
                series.min(),
                series.max(),
                series.skew(),
                series.kurt()
            ]
        })

        st.dataframe(stats, use_container_width=True, hide_index=True)

        fig = px.histogram(
            filtered,
            x=variable,
            marginal="violin",
            title=f"Statistical Distribution: {variable}"
        )

        st.plotly_chart(fig, use_container_width=True)

# ==========================================
# PAGE 7: DATA QUALITY
# ==========================================

elif page == "Data Quality":

    st.header("Data Quality Assessment")

    missing = filtered.isna().sum()

    missing_df = pd.DataFrame({
        "Variable": missing.index,
        "Missing Values": missing.values,
        "Missing Percentage": (
            missing.values / max(len(filtered), 1)
        ) * 100
    }).sort_values("Missing Percentage", ascending=False)

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Missing Cells", f"{missing.sum():,}")
    c2.metric("Duplicate Rows", f"{filtered.duplicated().sum():,}")
    c3.metric(
        "Complete Rows",
        f"{filtered.dropna().shape[0]:,}"
    )

    fig = px.bar(
        missing_df.head(20),
        x="Variable",
        y="Missing Percentage",
        title="Missing Data by Variable"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Missing Data Details")
    st.dataframe(missing_df, use_container_width=True, hide_index=True)

# ==========================================
# PAGE 8: DATA EXPLORER
# ==========================================

elif page == "Data Explorer":

    st.header("Interactive Data Explorer")

    st.write("Explore the records in the selected dataset.")

    search_columns = st.multiselect(
        "Select columns to display",
        filtered.columns.tolist(),
        default=filtered.columns.tolist()[:8]
    )

    if search_columns:
        st.dataframe(
            filtered[search_columns],
            use_container_width=True,
            height=450
        )

    st.download_button(
        "Download Filtered Dataset",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="fhs_filtered_data.csv",
        mime="text/csv"
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Framingham Heart Study | Cardiovascular Risk Intelligence "
    "| Exploratory analysis, not a clinical diagnostic tool."
)

# =====================================
# DATASET CONNECTION
# =====================================

DATA_PATH = Path(__file__).parent / "fhs_full.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

if not DATA_PATH.exists():
    st.error("Dataset not found. Check your GitHub repository.")
    st.stop()

df = load_data()

# Clean column names
df.columns = df.columns.str.strip()

# Dataset information
st.success(f"Dataset successfully loaded: {len(df):,} records")

