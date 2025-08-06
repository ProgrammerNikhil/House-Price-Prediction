import streamlit as st
import joblib
import numpy as np

# pehle model ko loadd karennnge
model = joblib.load("RandomForestClassifier_model.pkl")
le = joblib.load("location_encoder.pkl")  

location_names = le.classes_ 
#streemlit start

st.title("House Price Category Prediction")

st.markdown("""
Welcome to the **House Price Prediction App**!  
This application uses **Machine Learning** to predict the estimated price of a house based on various features like:
- 📍 **Location**
- 📐 **Total Area (sqft)**
- 🛏️ **BHK (Bedrooms)**
- 🚿 **Bathrooms**
Whether you're a buyer, seller, or real estate analyst, this tool gives you **accurate and fast predictions** using a trained regression model and advanced data processing techniques.
🔍 Simply **select the values** from the sidebar and get the predicted house price in seconds!
""")

# FEATEARS FOR PRIDICTION
location_input = st.selectbox("Select Location", location_names)
total_sqft = st.number_input("Total Square Feet", min_value=100)
bath = st.slider("Number of Bathrooms", 1, 10, 2)
bhk = st.slider("Number of BHK", 1, 10, 3)

#cliick pridect 
if st.button("Predict price"):
    # name str to INT DATA 
    location_encoded = le.transform([location_input])[0]

    # INPUT AND OUTPURT 
    input_data = np.array([[location_encoded, total_sqft, bath, bhk]])

    prediction = model.predict(input_data)[0]

    st.success(f"Predicted Price Category: {prediction * 10000}")
