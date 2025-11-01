import streamlit as st
import pandas as pd
import joblib
import numpy as np
import re
import os
import google.generativeai as genai
from dotenv import load_dotenv

# -------------------------------------------------------------
# 1️⃣ Load trained model and preprocessing objects
# -------------------------------------------------------------
model = joblib.load('model.pkl')
region_encoder = joblib.load('region_encoder.pkl')
powertrain_encoder = joblib.load('powertrain_encoder.pkl')

# -------------------------------------------------------------
# 2️⃣ App Title
# -------------------------------------------------------------
st.set_page_config(page_title="EV Sales Prediction + Chatbot", page_icon="⚡")
st.title("🚗⚡EV Sales Prediction")
st.write("Predict EV sales or chat about EV trends using AI 🤖")

# -------------------------------------------------------------
# 3️⃣ Load dataset for lag feature computation
# -------------------------------------------------------------
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("IEA_Global_EV_Data_2010-24.csv")
        return df
    except:
        st.warning("Dataset not found. Lag features will be approximated.")
        return None

data = load_data()

# -------------------------------------------------------------
# 4️⃣ Helper Function: Compute Lag Features
# -------------------------------------------------------------
def compute_lags(region, powertrain, year):
    lag_1, lag_2 = 0, 0
    if data is not None:
        subset = data[
            (data['region'] == region) &
            (data['powertrain'] == powertrain) &
            (data['parameter'] == 'EV sales')
        ]
        subset = subset[['year', 'value']].dropna().sort_values('year')

        if len(subset) > 0:
            lag_1 = subset[subset['year'] == year - 1]['value'].values[-1] if (year - 1) in subset['year'].values else subset['value'].iloc[-1]
            lag_2 = subset[subset['year'] == year - 2]['value'].values[-1] if (year - 2) in subset['year'].values else subset['value'].iloc[-1]
    return lag_1, lag_2

# -------------------------------------------------------------
# 5️⃣ Prediction Function
# -------------------------------------------------------------
def predict_sales(region, powertrain, year):
    try:
        lag_1, lag_2 = compute_lags(region, powertrain, year)
        years_since_start = year - 2010

        input_df = pd.DataFrame({
            'year': [year],
            'years_since_start': [years_since_start],
            'region_enc': [region_encoder.transform([region])[0]],
            'powertrain_enc': [powertrain_encoder.transform([powertrain])[0]],
            'lag_1': [lag_1],
            'lag_2': [lag_2]
        })

        pred = model.predict(input_df)[0]
        return int(pred)
    except Exception as e:
        return f"Error during prediction: {e}"

# -------------------------------------------------------------
# 6️⃣ Manual Prediction Section (UI)
# -------------------------------------------------------------
st.header("🔧 Manual EV Sales Prediction")

region_list = sorted(region_encoder.classes_)
powertrain_list = sorted(powertrain_encoder.classes_)

region = st.selectbox("Select Region", region_list)
powertrain = st.selectbox("Select Powertrain Type", powertrain_list)
year = st.number_input("Select Year for Prediction", min_value=2010, max_value=2035, value=2025, step=1)

if st.button("🚀 Predict EV Sales"):
    pred = predict_sales(region, powertrain, year)
    st.success(f"🔮 Predicted EV Sales for {region} ({powertrain}) in {year}: **{pred:,} vehicles**")

# -------------------------------------------------------------
# 💬 7️⃣ EV Insights Chatbot (Gemini Integrated + ML + Memory)
# -------------------------------------------------------------
st.markdown("---")
st.markdown("## 🤖 EV Insights Chatbot (Gemini 2.5 Flash + ML Memory)")
st.caption("Ask about EV sales, sustainability, or future market trends.")

# Load environment variables
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("⚠️ GEMINI_API_KEY not found! Please add it to your .env file.")
else:
    genai.configure(api_key=api_key)

# Initialize chat history and memory
if "gemini_chat" not in st.session_state:
    st.session_state["gemini_chat"] = []
if "conversation_context" not in st.session_state:
    st.session_state["conversation_context"] = ""

# Display previous chat messages
for msg in st.session_state["gemini_chat"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# -------------------------------------------------------------
# 🧠 Detect if user wants prediction
# -------------------------------------------------------------
def extract_prediction_request(text):
    regions = list(region_encoder.classes_)
    powertrains = list(powertrain_encoder.classes_)
    
    region = next((r for r in regions if r.lower() in text.lower()), None)
    powertrain = next((p for p in powertrains if p.lower() in text.lower()), None)
    year_match = re.search(r"(20\d{2})", text)
    year = int(year_match.group(1)) if year_match else None

    return region, powertrain, year

# -------------------------------------------------------------
# 🧩 Chatbot Interaction (Context + Prediction)
# -------------------------------------------------------------
if user_prompt := st.chat_input("Ask about EV sales or market trends..."):
    # Add user message
    st.chat_message("user").markdown(user_prompt)
    st.session_state["gemini_chat"].append({"role": "user", "content": user_prompt})

    # Detect prediction request
    region, powertrain, year = extract_prediction_request(user_prompt)
    assistant_message = ""

    if region and powertrain and year:
        # Predict using ML model
        result = predict_sales(region, powertrain, year)
        assistant_message = f"📊 Predicted EV Sales for **{region} ({powertrain}) in {year}**: **{result:,} vehicles**"
        st.session_state["conversation_context"] += f"\nUser asked for sales prediction: {region}, {powertrain}, {year} -> {result} vehicles.\n"
    else:
        # General Gemini AI response (with context)
        try:
            gemini_model = genai.GenerativeModel("models/gemini-2.5-flash")
            response = gemini_model.generate_content(
                f"Previous conversation: {st.session_state['conversation_context']}\nUser: {user_prompt}"
            )
            assistant_message = response.text
            st.session_state["conversation_context"] += f"\nUser: {user_prompt}\nAssistant: {assistant_message}\n"
        except Exception as e:
            assistant_message = f"⚠️ Error from Gemini: {str(e)}"

    # Display and save response
    st.chat_message("assistant").markdown(assistant_message)
    st.session_state["gemini_chat"].append({"role": "assistant", "content": assistant_message})

# -------------------------------------------------------------
# 8️⃣ Footer
# -------------------------------------------------------------
st.markdown("---")
st.caption("Developed by Saketh Chowdary | ⚡ EV Sales Forecasting + Gemini AI Chatbot 🤖")
