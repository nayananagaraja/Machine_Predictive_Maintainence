import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor

# -----------------------
# Load Data
# -----------------------
@st.cache_data
def load_data():
    df = pd.read_csv("machine_failure_dataset.csv")
    return df

df = load_data()

st.title("🔧 Predictive Maintenance Dashboard")

# -----------------------
# Sidebar Filters
# -----------------------
st.sidebar.header("Filters")

machine_types = st.sidebar.multiselect(
    "Select Machine Type",
    options=df["Machine_Type"].unique(),
    default=df["Machine_Type"].unique()
)

df = df[df["Machine_Type"].isin(machine_types)]

# -----------------------
# KPI SECTION
# -----------------------
st.subheader("📊 Key KPIs")

col1, col2, col3 = st.columns(3)

col1.metric("Avg Failure Risk", round(df["Failure_Risk"].mean(), 2))

high_risk_pct = (df["Failure_Risk"] > 0.7).mean() * 100
col2.metric("High Risk %", f"{high_risk_pct:.1f}%")

col3.metric("Avg Temperature", round(df["Temperature"].mean(), 2))

# -----------------------
# RISK DISTRIBUTION
# -----------------------
st.subheader("📈 Failure Risk Distribution")

fig = px.histogram(df, x="Failure_Risk", nbins=30)
st.plotly_chart(fig)

# -----------------------
# SENSOR VS RISK
# -----------------------
st.subheader("🔍 Sensor Impact on Failure Risk")

sensor = st.selectbox("Select Sensor", 
                      ["Temperature", "Vibration", "Power_Usage", "Humidity"])

fig = px.scatter(df, x=sensor, y="Failure_Risk",
                 color="Machine_Type",
                 title=f"{sensor} vs Failure Risk")

st.plotly_chart(fig)

# -----------------------
# CORRELATION HEATMAP
# -----------------------
st.subheader("🧠 Correlation Heatmap")

corr = df.corr(numeric_only=True)

fig = px.imshow(corr, text_auto=True)
st.plotly_chart(fig)

# -----------------------
# RISK SEGMENTATION
# -----------------------
st.subheader("⚠️ Risk Segmentation")

df["Risk_Level"] = pd.cut(df["Failure_Risk"],
                         bins=[0, 0.3, 0.7, 1],
                         labels=["Low", "Medium", "High"])

fig = px.pie(df, names="Risk_Level", title="Risk Distribution")
st.plotly_chart(fig)

# -----------------------
# MACHINE TYPE ANALYSIS
# -----------------------
st.subheader("🏭 Machine Type Analysis")

fig = px.box(df, x="Machine_Type", y="Failure_Risk",
             title="Failure Risk by Machine Type")

st.plotly_chart(fig)

# -----------------------
# FEATURE IMPORTANCE (ML)
# -----------------------
st.subheader("🤖 Feature Importance")

X = df.drop(columns=["Failure_Risk"])
X = pd.get_dummies(X)

y = df["Failure_Risk"]

model = RandomForestRegressor()
model.fit(X, y)

importance = pd.Series(model.feature_importances_, index=X.columns)
importance = importance.sort_values(ascending=False)

fig = px.bar(importance, title="Feature Importance")
st.plotly_chart(fig)

# -----------------------
# THRESHOLD ALERTS
# -----------------------
st.subheader("🚨 Threshold Alerts")

df["High_Temp"] = df["Temperature"] > 80
df["High_Vibration"] = df["Vibration"] > 50

alerts = df[["High_Temp", "High_Vibration"]].mean() * 100

st.write("Percentage of Threshold Breaches:")
st.write(alerts)

# -----------------------
# RAW DATA
# -----------------------
st.subheader("📄 Data Preview")
st.dataframe(df)