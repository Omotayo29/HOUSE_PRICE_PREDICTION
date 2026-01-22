import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model

# 1. Page Configuration & Styling
st.set_page_config(page_title="House Price Predictor", layout="centered")

# Injecting CSS/HTML directly for a professional look without index.html
st.markdown("""
    <style>
    .main {
        background-color: #f0f2f6;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #007bff;
        color: white;
    }
    .header-text {
        text-align: center;
        color: #1f1f1f;
        padding-bottom: 20px;
    }
    </style>
    <div class="header-text">
        <h1>🏡 Real Estate Price Predictor</h1>
        <p>AI-driven property valuation based on 246 data points</p>
    </div>
    """, unsafe_allow_html=True)

# 2. Model Loading
@st.cache_resource
def load_nn_model():
    # Loading your uploaded model.h5
    return load_model('model.h5', compile=False)

model = load_nn_model()

# 3. User Input Section
st.subheader("Property Characteristics")
col1, col2 = st.columns(2)

with col1:
    sqft = st.number_input("Square Footage", min_value=100, value=2000)
    bathrooms = st.number_input("Number of Bathrooms", min_value=1, value=2)

with col2:
    bedrooms = st.number_input("Number of Bedrooms", min_value=1, value=3)
    stories = st.selectbox("Floors/Stories", [1, 2, 3, 4])

# 4. Prediction Pipeline
if st.button("Calculate Market Value"):
    try:
        # Your model expects 246 features. 
        # Here we create a placeholder array of zeros.
        input_vector = np.zeros((1, 246))
        
        # Mapping the first few inputs (Adjust indices based on your training data order)
        input_vector[0, 0] = sqft
        input_vector[0, 1] = bedrooms
        input_vector[0, 2] = bathrooms
        input_vector[0, 3] = stories
        
        # Run prediction
        prediction = model.predict(input_vector)
        price = prediction[0][0]

        # Display Result
        st.success(f"### Predicted House Price: ${price:,.2f}")
        
    except Exception as e:
        st.error(f"Prediction Error: {e}")

st.info("Note: This model utilizes a 246-feature input vector, including one-hot encoded categorical variables.")