
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="FHS Cardiovascular Risk Intelligence",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 2. CUSTOM DESIGN
# =========================================================

st.markdown("""
<style>
.stApp {
    background-color: #F3F6FA;
}

[data-testid="stSidebar"] {
    background-color: #10243A;
}

[data-testid="stSidebar"] * {
    color: white !important;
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

div[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #E1E8F0;
    padding: 18px;
    border-radius: 12px;
}

div[data-testid="stMetricValue"] {
    color: #10243A;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# 3. DATASET CONNECTION
# =========================================================

DATA_PATH = Path(__file__).parent / "fhs_full.csv"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

if not DATA_PATH.exists():
    st.error(
        "Dataset not found. Ensure fhs_full.csv "
        "is available beside this Python file."
    )
    st.stop()

df = load_data()

df.columns = df.columns.astype(str).str.strip()

# Remove completely empty columns
df = df.dropna(axis=1, how="all")

# Convert known analytical variables to numeric
known_numeric = [
    "age1", "sex1", "totchol1", "hdlc3", "ldlc3",
    "sysbp1", "diabp1", "bmi1", "cigpday1",
    "death", "stroke", "cvd", "prevchd1", "prevmi1"
]

for col in known_numeric:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# =========================================================
# 4. VARIABLE DEFINITIONS
# =========================================================

risk_variables = {
    "Age": "age1",
    "Total Cholesterol": "totchol1",
    "HDL Cholesterol": "hdlc3",
    "LDL Cholesterol": "ldlc3",
    "Systolic Blood Pressure": "sysbp1",
    "Diastolic Blood Pressure": "diabp1",
    "Body Mass Index": "bmi1",
    "Cigarettes Per Day": "cigpday1"
}

outcome_variables = {
    "Cardiovascular Disease": "cvd",
    "Stroke": "stroke",
    "Death": "death",
    "Previous Coronary Heart Disease": "prevchd1",
    "Previous Myocardial Infarction": "prevmi1"
}

def available(col):
    return col in df.columns

def binary_rate(data, col):
    if col not in data.columns:
        return None

    values = data[col].dropna()

    if values.empty:
        return None

    if not set(values.unique()).issubset({0, 1}):
        return None

    return values.mean() * 100

def numeric_columns(data):
    return data.select_dtypes(include=np.number).columns.tolist()

def safe_mean(data, col):
    if col in data.columns:
        return data[col].mean()
    return np.nan

def fmt(value, decimals=2):
    if pd.isna(value):
        return "N/A"
    return f"{value:,.{decimals}f}"

# =========================================================
# 5. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("❤️ FHS INTELLIGENCE")
st.sidebar.caption("Cardiovascular Analytics Platform")
st.sidebar.divider()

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

page = st.sidebar.radio(
    "DASHBOARD NAVIGATION",
    pages
)

st.sidebar.divider()

st.sidebar.subheader("DATASET INFORMATION")
st.sidebar.write(f"Records: {len(df):,}")
st.sidebar.write(f"Variables: {len(df.columns):,}")

# =========================================================
# 6. GLOBAL FILTERS
# =========================================================

filtered = df.copy()

st.sidebar.subheader("ANALYSIS FILTERS")

if available("age1") and df["age1"].notna().any():

    age_min = int(df["age1"].min())
    age_max = int(df["age1"].max())

    if age_min < age_max:
        age_range = st.sidebar.slider(
            "Age range",
            min_value=age_min,
            max_value=age_max,
            value=(age_min, age_max)
        )

        filtered = filtered[
            filtered["age1"].between(
                age_range[0], age_range[1]
            )
        ]

if available("sex1") and df["sex1"].notna().any():

    sex_values = sorted(
        df["sex1"].dropna().unique().tolist()
    )

    selected_sex = st.sidebar.multiselect(
        "Sex code",
        options=sex_values,
        default=sex_values
    )

    filtered = filtered[
        filtered["sex1"].isin(selected_sex)
    ]

st.sidebar.caption(
    f"Filtered records: {len(filtered):,}"
)

# =========================================================
# 7. MAIN DASHBOARD HEADER
# =========================================================

st.markdown(
    '<div class="main-title">'
    'FHS Cardiovascular Risk Intelligence'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Advanced analysis of cardiovascular risk factors, '
    'population characteristics and health outcomes'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

# =========================================================
# PAGE 1: EXECUTIVE INTELLIGENCE
# =========================================================

if page == "Executive Intelligence":

    st.header("Executive Intelligence")
    st.write(
        "A high-level overview of the Framingham dataset."
    )

    total = len(filtered)
    variables = len(filtered.columns)
    missing = int(filtered.isna().sum().sum())

    completeness = (
        100 * (1 - missing / filtered.size)
        if filtered.size else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Participants", f"{total:,}")
    c2.metric("Variables", f"{variables:,}")
    c3.metric("Missing Cells", f"{missing:,}")
    c4.metric("Data Completeness", f"{completeness:.1f}%")

    st.subheader("Cardiovascular Outcome KPIs")

    outcome_cols = [
        (name, col)
        for name, col in outcome_variables.items()
        if available(col)
    ]

    if outcome_cols:

        metric_columns = st.columns(
            min(4, len(outcome_cols))
        )

        for i, (name, col) in enumerate(outcome_cols):

            rate = binary_rate(filtered, col)

            with metric_columns[i % len(metric_columns)]:

                if rate is not None:
                    st.metric(
                        name,
                        f"{rate:.2f}%",
                        help="Percentage of non-missing observations coded 1."
                    )
                else:
                    st.metric(name, "Check coding")

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Participant Age Distribution")

        if available("age1"):

            fig = px.histogram(
                filtered,
                x="age1",
                nbins=25,
                title="Age Distribution",
                color_discrete_sequence=["#176B87"]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    with right:

        st.subheader("Risk Factor Overview")

        available_risks = [
            name for name, col in risk_variables.items()
            if available(col)
        ]

        st.write(available_risks)

        if available("sex1"):

            fig = px.histogram(
                filtered,
                x="sex1",
                title="Participant Distribution by Sex Code",
                color_discrete_sequence=["#E09F3E"]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    st.subheader("Executive Statistical Summary")

    summary_cols = [
        col for col in risk_variables.values()
        if available(col)
    ]

    if summary_cols:

        st.dataframe(
            filtered[summary_cols].describe().T,
            use_container_width=True
        )

# =========================================================
# PAGE 2: POPULATION INSIGHTS
# =========================================================

elif page == "Population Insights":

    st.header("Population Insights")

    left, right = st.columns(2)

    with left:

        st.subheader("Age Distribution")

        if available("age1"):

            fig = px.histogram(
                filtered,
                x="age1",
                nbins=30,
                marginal="box",
                title="Distribution of Participant Ages",
                color_discrete_sequence=["#176B87"]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    with right:

        st.subheader("Sex Distribution")

        if available("sex1"):

            counts = (
                filtered["sex1"]
                .value_counts()
                .rename_axis("Sex Code")
                .reset_index(name="Participants")
            )

            fig = px.pie(
                counts,
                names="Sex Code",
                values="Participants",
                hole=0.45,
                title="Participants by Sex Code"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    if available("age1") and available("sex1"):

        st.subheader("Age Distribution by Sex Code")

        fig = px.box(
            filtered,
            x="sex1",
            y="age1",
            color="sex1",
            title="Age Comparison by Sex Code"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.info(
        "Sex codes are displayed as recorded. "
        "Consult the dataset codebook before assigning "
        "labels such as male or female."
    )

# =========================================================
# PAGE 3: RISK FACTOR INTELLIGENCE
# =========================================================

elif page == "Risk Factor Intelligence":

    st.header("Clinical Risk Factor Intelligence")

    available_risks = {
        name: col
        for name, col in risk_variables.items()
        if available(col)
    }

    if available_risks:

        selected_name = st.selectbox(
            "Select a risk factor",
            list(available_risks.keys())
        )

        col = available_risks[selected_name]

        values = filtered[col].dropna()

        if not values.empty:

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Mean", fmt(values.mean()))
            c2.metric("Median", fmt(values.median()))
            c3.metric("Minimum", fmt(values.min()))
            c4.metric("Maximum", fmt(values.max()))

            st.subheader(
                f"{selected_name}: Distribution Analysis"
            )

            fig = px.histogram(
                filtered,
                x=col,
                nbins=30,
                marginal="box",
                title=f"Distribution of {selected_name}",
                color_discrete_sequence=["#176B87"]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            if available("age1") and col != "age1":

                st.subheader(
                    f"{selected_name} and Age Relationship"
                )

                fig = px.scatter(
                    filtered,
                    x="age1",
                    y=col,
                    opacity=0.55,
                    trendline="ols",
                    title=f"{selected_name} against Age"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

        else:
            st.warning("No valid observations for this variable.")

    else:
        st.warning("No recognized risk factor variables found.")

    st.divider()

    st.subheader("Risk Factor Descriptive Statistics")

    available_cols = [
        col for col in risk_variables.values()
        if available(col)
    ]

    if available_cols:
        st.dataframe(
            filtered[available_cols].describe().T,
            use_container_width=True
        )

# =========================================================
# PAGE 4: CARDIOVASCULAR OUTCOMES
# =========================================================

elif page == "Cardiovascular Outcomes":

    st.header("Cardiovascular Outcomes Analysis")

    available_outcomes = {
        name: col
        for name, col in outcome_variables.items()
        if available(col)
    }

    if available_outcomes:

        results = []

        for name, col in available_outcomes.items():

            rate = binary_rate(filtered, col)

            results.append({
                "Outcome": name,
                "Recorded Cases": int(
                    filtered[col].eq(1).sum()
                ),
                "Non-missing Records": int(
                    filtered[col].notna().sum()
                ),
                "Prevalence (%)": rate
            })

        outcome_df = pd.DataFrame(results)

        st.subheader("Outcome Summary")

        st.dataframe(
            outcome_df,
            use_container_width=True,
            hide_index=True
        )

        chart_df = outcome_df.dropna(
            subset=["Prevalence (%)"]
        )

        if not chart_df.empty:

            st.subheader("Outcome Prevalence")

            fig = px.bar(
                chart_df,
                x="Outcome",
                y="Prevalence (%)",
                text_auto=".2f",
                color="Outcome",
                title="Prevalence of Recorded Binary Outcomes"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    else:
        st.warning(
            "No recognized outcome columns were found."
        )

    st.info(
        "Prevalence calculations assume binary 0/1 coding. "
        "Previous CHD and previous MI are baseline conditions, "
        "not necessarily incident outcomes."
    )

# =========================================================
# PAGE 5: RISK RELATIONSHIPS
# =========================================================

elif page == "Risk Relationships":

    st.header("Risk Factor Relationships")

    variables = [
        col for col in risk_variables.values()
        if col in filtered.columns
        and pd.api.types.is_numeric_dtype(filtered[col])
    ]

    if len(variables) >= 2:

        st.subheader("Correlation Matrix")

        corr = filtered[variables].corr()

        fig = px.imshow(
            corr,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Correlation Between Clinical Variables"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.divider()

        st.subheader("Explore Variable Relationships")

        c1, c2 = st.columns(2)

        with c1:
            x = st.selectbox(
                "X-axis variable",
                variables
            )

        with c2:
            y = st.selectbox(
                "Y-axis variable",
                [v for v in variables if v != x]
            )

        plot_df = filtered[[x, y]].dropna()

        if not plot_df.empty:

            fig = px.scatter(
                plot_df,
                x=x,
                y=y,
                opacity=0.6,
                trendline="ols",
                title=f"{y} against {x}"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            correlation = plot_df[x].corr(plot_df[y])

            st.metric(
                "Pearson Correlation",
                fmt(correlation, 3)
            )

    else:
        st.warning(
            "At least two numeric risk factor variables are required."
        )

# =========================================================
# PAGE 6: STATISTICAL ANALYSIS
# =========================================================

elif page == "Statistical Analysis":

    st.header("Statistical Intelligence")

    variables = numeric_columns(filtered)

    if variables:

        selected = st.selectbox(
            "Choose a variable",
            variables
        )

        series = filtered[selected].dropna()

        if not series.empty:

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Mean", fmt(series.mean()))
            c2.metric("Median", fmt(series.median()))
            c3.metric("Variance", fmt(series.var()))
            c4.metric("Standard Deviation", fmt(series.std()))

            stats = pd.DataFrame({
                "Statistic": [
                    "Count",
                    "Mean",
                    "Median",
                    "Standard Deviation",
                    "Variance",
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
                    series.var(),
                    series.min(),
                    series.max(),
                    series.skew(),
                    series.kurt()
                ]
            })

            st.subheader("Descriptive Statistics")

            st.dataframe(
                stats,
                use_container_width=True,
                hide_index=True
            )

            st.subheader("Distribution Analysis")

            fig = px.histogram(
                filtered,
                x=selected,
                marginal="violin",
                title=f"Distribution of {selected}"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Boxplot Analysis")

            fig = px.box(
                filtered,
                y=selected,
                title=f"Boxplot of {selected}"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    else:
        st.warning("No numeric variables are available.")

# =========================================================
# PAGE 7: DATA QUALITY
# =========================================================

elif page == "Data Quality":

    st.header("Data Quality Assessment")

    missing = filtered.isna().sum()

    total_missing = int(missing.sum())

    duplicate_count = int(filtered.duplicated().sum())

    completeness = (
        100 * (1 - total_missing / filtered.size)
        if filtered.size else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Missing Cells", f"{total_missing:,}")
    c2.metric("Duplicate Rows", f"{duplicate_count:,}")
    c3.metric("Complete Rows", f"{filtered.dropna().shape[0]:,}")
    c4.metric("Completeness", f"{completeness:.2f}%")

    st.divider()

    missing_df = pd.DataFrame({
        "Variable": missing.index,
        "Missing Values": missing.values,
        "Missing Percentage": (
            missing.values / max(len(filtered), 1)
        ) * 100
    })

    missing_df = missing_df.sort_values(
        "Missing Percentage",
        ascending=False
    )

    st.subheader("Missing Data Analysis")

    fig = px.bar(
        missing_df.head(20),
        x="Variable",
        y="Missing Percentage",
        title="Top 20 Variables by Missing Percentage"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        missing_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Outlier Detection")

    numeric = numeric_columns(filtered)

    if numeric:

        selected = st.selectbox(
            "Select variable for outlier analysis",
            numeric
        )

        values = filtered[selected].dropna()

        if not values.empty:

            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)
            iqr = q3 - q1

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            outliers = values[
                (values < lower) | (values > upper)
            ]

            st.metric(
                "Potential Outliers",
                f"{len(outliers):,}"
            )

            st.write(f"Lower boundary: {lower:.2f}")
            st.write(f"Upper boundary: {upper:.2f}")

            fig = px.box(
                filtered,
                y=selected,
                title=f"Outlier Assessment: {selected}"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "IQR identifies potential outliers, "
                "not necessarily erroneous observations."
            )

# =========================================================
# PAGE 8: DATA EXPLORER
# =========================================================

elif page == "Data Explorer":

    st.header("Interactive Data Explorer")

    st.write(
        "Explore, inspect and download the filtered dataset."
    )

    selected_columns = st.multiselect(
        "Choose columns to display",
        filtered.columns.tolist(),
        default=filtered.columns.tolist()[:8]
    )

    if selected_columns:

        st.dataframe(
            filtered[selected_columns],
            use_container_width=True,
            height=450
        )

    st.divider()

    st.subheader("Download Data")

    st.download_button(
        label="Download Filtered Dataset CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="fhs_filtered_dataset.csv",
        mime="text/csv"
    )

    st.download_button(
        label="Download Descriptive Statistics",
        data=filtered.describe(
            include="all"
        ).to_csv().encode("utf-8"),
        file_name="fhs_descriptive_statistics.csv",
        mime="text/csv"
    )

# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Framingham Heart Study | Cardiovascular Risk Intelligence "
    "| Exploratory data analysis, not a clinical diagnostic tool."
)
