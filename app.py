
import streamlit as st
import pandas as pd
import pickle
import plotly.express as px

# Page Setup
st.set_page_config(
    page_title="Semi-Supervised Learning",
    page_icon="🏥",
    layout="wide"
)

# Load Dataset
df = pd.read_csv("patients_semi_supervised.csv")

# Load Model
with open("semi_supervised_model.pkl", "rb") as file:
    saved_data = pickle.load(file)

model = saved_data["model"]
scaler = saved_data["scaler"]

# Prepare Dataset
columns = [
    "Age",
    "BMI",
    "Glucose",
    "Blood_Pressure",
    "Cholesterol"
]

data = df[columns].copy()

# Convert Target Labels
df["Risk"] = df["Risk"].replace({
    "Unknown": -1,
    "Low": 0,
    "High": 1
})

# Predict Risk for Dataset
data_scaled = scaler.transform(data)
data["Risk"] = model.predict(data_scaled)

data["Risk"] = data["Risk"].map({
    0: "Low",
    1: "High"
})

# Sidebar
st.sidebar.title("🏥 PATIENT RISK SYSTEM")
st.sidebar.caption("SEMI-SUPERVISED LEARNING")

page = st.sidebar.selectbox(
    "Choose Section",
    [
        "Dashboard",
        "Risk Prediction",
        "Risk Analysis",
        "Patient Records"
    ]
)

st.sidebar.divider()
st.sidebar.info("Algorithm: Self Training Classifier")

# DASHBOARD PAGE
if page == "Dashboard":

    st.title("🏥 Semi-Supervised Learning")
    st.subheader("Patient Risk Analysis Dashboard")

    st.write(
        "Analyze patient health information and classify "
        "patients into Low Risk and High Risk categories."
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Patients", len(data))

    col2.metric(
        "Low Risk",
        (data["Risk"] == "Low").sum()
    )

    col3.metric(
        "High Risk",
        (data["Risk"] == "High").sum()
    )

    col4.metric(
        "Average Age",
        round(data["Age"].mean(), 2)
    )

    st.divider()

    st.subheader("Patient Risk Distribution")

    risk_count = (
        data["Risk"]
        .value_counts()
        .reset_index()
    )

    risk_count.columns = ["Risk", "Patients"]

    fig = px.pie(
        risk_count,
        names="Risk",
        values="Patients",
        title="Low Risk vs High Risk",
        hole=0.4
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Patient Dataset")

    st.dataframe(
        data.head(10),
        use_container_width=True,
        hide_index=True
    )

# RISK PREDICTION PAGE
elif page == "Risk Prediction":

    st.title("🔍 Patient Risk Prediction")

    st.write("Enter patient details to predict the risk category.")

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Patient Information")

        age = st.number_input(
            "Age", min_value=1.0, value=35.0
        )

        bmi = st.number_input(
            "BMI", min_value=0.1, value=24.5
        )

        glucose = st.number_input(
            "Glucose", min_value=0.1, value=110.0
        )

        bp = st.number_input(
            "Blood Pressure", min_value=0.1, value=120.0
        )

        cholesterol = st.number_input(
            "Cholesterol", min_value=0.1, value=190.0
        )

        predict = st.button(
            "Predict Patient Risk",
            use_container_width=True
        )

    with right:

        st.subheader("Model Information")

        st.info(
            "Algorithm: Self Training Classifier\n\n"
            "Base Model: Random Forest Classifier\n\n"
            "Unlabeled Data: Unknown Risk\n\n"
            "Features: 5 Numerical Columns"
        )

    if predict:

        input_data = pd.DataFrame([{
            "Age": age,
            "BMI": bmi,
            "Glucose": glucose,
            "Blood_Pressure": bp,
            "Cholesterol": cholesterol
        }])

        input_scaled = scaler.transform(input_data)

        prediction = model.predict(input_scaled)

        risk = "High Risk" if int(prediction[0]) == 1 else "Low Risk"

        st.divider()

        if int(prediction[0]) == 1:
            st.error(f"Predicted Result: {risk}")
        else:
            st.success(f"Predicted Result: {risk}")

        st.write("Patient Input Details")

        st.dataframe(
            input_data,
            use_container_width=True,
            hide_index=True
        )

# RISK ANALYSIS PAGE
elif page == "Risk Analysis":

    st.title("📈 Patient Risk Analysis")

    st.write("Explore patient health data and predicted risk.")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        fig1 = px.histogram(
            data,
            x="Age",
            color="Risk",
            title="Age Distribution by Risk",
            nbins=20
        )

        st.plotly_chart(fig1, use_container_width=True)

    with col2:

        fig2 = px.scatter(
            data,
            x="BMI",
            y="Glucose",
            color="Risk",
            title="BMI vs Glucose"
        )

        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    fig3 = px.box(
        data,
        x="Risk",
        y="Cholesterol",
        color="Risk",
        title="Cholesterol Distribution by Risk"
    )

    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Average Health Values")

    avg_data = (
        data.groupby("Risk")[columns]
        .mean()
        .round(2)
        .reset_index()
    )

    st.dataframe(
        avg_data,
        use_container_width=True,
        hide_index=True
    )

# PATIENT RECORDS PAGE
elif page == "Patient Records":

    st.title("📁 Patient Records")

    st.write("View and filter patient risk information.")

    selected_risk = st.selectbox(
        "Select Risk Category",
        ["All", "Low", "High"]
    )

    if selected_risk == "All":

        records = data.copy()

    else:

        records = data[
            data["Risk"] == selected_risk
        ]

    st.metric("Total Patients", len(records))

    st.dataframe(
        records,
        use_container_width=True,
        hide_index=True
    )

    csv = records.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Patient Records",
        data=csv,
        file_name="patient_risk_records.csv",
        mime="text/csv"
    )
