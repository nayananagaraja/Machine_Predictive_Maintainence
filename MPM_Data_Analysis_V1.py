import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor

# -----------------------
# CONFIG
# -----------------------
st.set_page_config(page_title="Predictive Maintenance Dashboard", layout="wide")

# -----------------------
# LOAD DATA
# -----------------------
@st.cache_data
def load_data():
    df = pd.read_csv("machine_failure_dataset.csv")
    return df

df = load_data()

st.title("🔧 Predictive Maintenance Dashboard")

# -----------------------
# SIDEBAR
# -----------------------
st.sidebar.header("🔍 Filters")

machine_types = st.sidebar.multiselect(
    "Machine Type",
    options=df["Machine_Type"].unique(),
    default=df["Machine_Type"].unique()
)

df = df[df["Machine_Type"].isin(machine_types)]

# -----------------------
# KPIs
# -----------------------
st.subheader("📊 Key KPIs")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Avg Failure Risk", f"{df['Failure_Risk'].mean():.2f}")
col2.metric("Max Risk", f"{df['Failure_Risk'].max():.2f}")
col3.metric("Avg Temp", f"{df['Temperature'].mean():.1f}")
col4.metric("Avg Vibration", f"{df['Vibration'].mean():.1f}")

# -----------------------
# FAILURE RISK DISTRIBUTION
# -----------------------
st.subheader("📈 Failure Risk Distribution")

fig = px.histogram(df, x="Failure_Risk", nbins=30)
st.plotly_chart(fig, use_container_width=True)

# -----------------------
# 🌡️ TEMPERATURE ANALYSIS (IMPROVED)
# -----------------------
st.subheader("🌡️ Temperature vs Failure Risk (Improved)")

col1, col2 = st.columns(2)

with col1:
    fig = px.scatter(
        df,
        x="Temperature",
        y="Failure_Risk",
        color="Machine_Type",
        trendline="lowess"
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    df['Temp_Bin'] = pd.cut(df['Temperature'], bins=10).astype(str)

    temp_trend = df.groupby('Temp_Bin')['Failure_Risk'].mean().reset_index()

    fig = px.line(
        temp_trend,
        x='Temp_Bin',
        y='Failure_Risk',
        markers=True,
        title="Avg Risk by Temperature Range"
    )

    st.plotly_chart(fig, use_container_width=True)

# -----------------------
# SENSOR ANALYSIS
# -----------------------
st.subheader("🔍 Sensor vs Failure Risk")

sensor = st.selectbox(
    "Select Sensor",
    ["Vibration", "Power_Usage", "Humidity"]
)

fig = px.scatter(
    df,
    x=sensor,
    y="Failure_Risk",
    color="Machine_Type",
    trendline="lowess"
)

st.plotly_chart(fig, use_container_width=True)

# -----------------------
# 🧠 CORRELATION HEATMAP (IMPROVED)
# -----------------------
st.subheader("🧠 Correlation Heatmap")

corr = df.corr(numeric_only=True)

fig = px.imshow(
    corr,
    text_auto=True,
    color_continuous_scale="RdBu",
    zmin=-1,
    zmax=1,
    title="Correlation Matrix (-1 to +1)"
)

st.plotly_chart(fig, use_container_width=True)

# -----------------------
# CORRELATION WITH TARGET
# -----------------------
st.subheader("📌 Correlation with Failure Risk")

corr_target = corr["Failure_Risk"].sort_values(ascending=False)

st.dataframe(corr_target)

# -----------------------
# RISK SEGMENTATION
# -----------------------
st.subheader("⚠️ Risk Segmentation")

df["Risk_Level"] = pd.cut(
    df["Failure_Risk"],
    bins=[0, 0.3, 0.7, 1],
    labels=["Low", "Medium", "High"]
)

fig = px.pie(df, names="Risk_Level", title="Risk Distribution")
st.plotly_chart(fig, use_container_width=True)

# -----------------------
# MACHINE TYPE ANALYSIS
# -----------------------
st.subheader("🏭 Machine Type Analysis")

fig = px.box(
    df,
    x="Machine_Type",
    y="Failure_Risk",
    title="Failure Risk by Machine Type"
)

st.plotly_chart(fig, use_container_width=True)

# -----------------------
# 🤖 FEATURE IMPORTANCE
# -----------------------
st.subheader("🤖 Feature Importance (ML)")

X = df.drop(columns=["Failure_Risk"])
X = pd.get_dummies(X)

y = df["Failure_Risk"]

model = RandomForestRegressor()
model.fit(X, y)

importance = pd.Series(model.feature_importances_, index=X.columns)
importance = importance.sort_values(ascending=False)

fig = px.bar(
    importance,
    title="Feature Importance"
)

st.plotly_chart(fig, use_container_width=True)

# -----------------------
# 🚨 THRESHOLD ALERTS
# -----------------------
st.subheader("🚨 Threshold Alerts")

df["High_Temp"] = df["Temperature"] > 80
df["High_Vibration"] = df["Vibration"] > 50

alerts = df[["High_Temp", "High_Vibration"]].mean() * 100

st.write("Percentage of Critical Conditions:")
st.dataframe(alerts)

# -----------------------
# DATA PREVIEW
# -----------------------
st.subheader("📄 Data Preview")
st.dataframe(df)