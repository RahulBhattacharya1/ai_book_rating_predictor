import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("models/rating_model.pkl")

st.title("📚 Book Rating Predictor")

# User inputs
pages = st.number_input("Number of Pages", min_value=1, max_value=2000, value=300)
ratings_count = st.number_input("Ratings Count", min_value=0, value=500)
reviews_count = st.number_input("Text Reviews Count", min_value=0, value=50)

# Predict
if st.button("Predict Rating"):
    input_df = pd.DataFrame([[pages, ratings_count, reviews_count]], 
                            columns=["  num_pages", "ratings_count", "text_reviews_count"])
    pred = model.predict(input_df)[0]
    st.success(f"Predicted Average Rating: {round(pred,2)} ⭐")
