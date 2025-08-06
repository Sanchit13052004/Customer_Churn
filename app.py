import streamlit as st
import pandas as pd
import pickle

# Load model and encoders
with open("customer_churn_model.pkl", "rb") as model_file:
    model_dict = pickle.load(model_file)
    model = model_dict['model']

with open("encoders.pkl", "rb") as encoder_file:
    encoders = pickle.load(encoder_file)

# Page config
st.set_page_config(page_title="Customer Churn Predictor", layout="wide", page_icon="📉")

# Sidebar Branding
with st.sidebar:
    st.image("https://dq8l4o3au0fto.cloudfront.net/images/Article_Images/ImageForArticle_187_17054357236518255.jpg", width=200)
    st.title("📉 Churn Predictor")
    st.markdown("Built using Streamlit + Machine Learning")
    st.markdown("---")
    st.markdown("👨‍🎓 College Project Showcase")
    st.markdown("📍 Real-time prediction for customer churn")

# Title
st.markdown("<h2 style='text-align:center'>🎯 Customer Churn Prediction App</h2>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center'>Enter customer information to check if they are likely to churn</p>", unsafe_allow_html=True)
st.markdown("---")

# Input columns
numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']
user_input = {}

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("🔢 Numeric Inputs")
    user_input['tenure'] = st.number_input("Tenure (months)", min_value=0, value=12)
    user_input['MonthlyCharges'] = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
    user_input['TotalCharges'] = st.number_input("Total Charges", min_value=0.0, value=1000.0)
    user_input['SeniorCitizen'] = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")

with col2:
    st.subheader("👤 Customer Attributes")
    for i, (col, encoder) in enumerate(encoders.items()):
        if col not in numeric_features and i % 2 == 0:
            options = list(encoder.classes_)
            user_input[col] = st.selectbox(col, options)

with col3:
    st.subheader("💼 Services / Contract")
    for i, (col, encoder) in enumerate(encoders.items()):
        if col not in numeric_features and i % 2 == 1:
            options = list(encoder.classes_)
            user_input[col] = st.selectbox(col, options)

# Predict Button
st.markdown("### 🔮 Click the button below to make prediction")
if st.button("🚀 Predict Churn", use_container_width=True):
    try:
        input_df = pd.DataFrame([user_input])

        # Encode categorical
        for col, encoder in encoders.items():
            if col not in numeric_features:
                input_df[col] = encoder.transform(input_df[col])

        # Ensure correct order
        input_df = input_df[model.feature_names_in_]

        # Predict
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]

        # Show results
        st.markdown("---")
        st.subheader("📊 Prediction Result")
        st.metric(label="📈 Churn Probability", value=f"{probability:.2%}")
        if prediction == 1:
            st.error("❌ The customer is likely to **CHURN**")
        else:
            st.success("✅ The customer is likely to **STAY**")

    except Exception as e:
        st.error(f"⚠️ Error during prediction:\n{e}")
        
        
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "🔧 Created with ❤️ by <b>Sanchit Junghare</b><br>"
    "📅 August 2025"
    "</div>",
    unsafe_allow_html=True
)
