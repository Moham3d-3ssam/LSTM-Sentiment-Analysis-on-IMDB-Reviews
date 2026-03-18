import streamlit as st
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ===========================================
# 🔹 Load Assets (Model & Tokenizer)
# ===========================================
@st.cache_resource
def load_assets():
    # Load the Keras model saved as a pickle file
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    
    # Load the Tokenizer
    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    
    return model, tokenizer

try:
    model, tokenizer = load_assets()
except Exception as e:
    st.error(f"Error loading files: {e}")
    st.stop()

# ===========================================
# 🔹 Page Config & Styling
# ===========================================
st.set_page_config(
    page_title="Sentiment Analysis AI",
    page_icon="🎭",
    layout="centered"
)

# Custom Dark Mode Styling matching your previous app
st.markdown("""
    <style>
    .stApp { background-color: #0E1117; color: #FAFAFA; }
    .stTextArea textarea {
        background-color: #262730 !important;
        color: white !important;
        border-radius: 10px !important;
    }
    </style>
    """, unsafe_allow_html=True)

# ===========================================
# 🔹 Main UI
# ===========================================
st.title("🎭 Movie Review Classifier")
st.write("Enter a movie review below to analyze its sentiment.")

# Input area
user_review = st.text_area("Review Text:", placeholder="e.g., The cinematography was brilliant and the acting was top-notch!")

if st.button("Analyze Sentiment ✨"):
    if user_review.strip():
        # 1. Convert text to sequences using the loaded tokenizer
        sequences = tokenizer.texts_to_sequences([user_review])
        
        # 2. Pad sequences (Ensure maxlen matches your training: 200)
        padded_input = pad_sequences(sequences, maxlen=200)
        
        # 3. Predict
        prediction = model.predict(padded_input)
        score = prediction[0][0]
        
        # 4. Display Results
        st.divider()
        if score > 0.5:
            st.success(f"### Result: Positive ✅")
            st.balloons()
        else:
            st.error(f"### Result: Negative ❌")
    else:
        st.warning("Please enter a review first!")

# ===========================================
# 🔹 Footer
# ===========================================
st.markdown("---")
st.caption("Developed with ❤️ by Mohamed Essam.")