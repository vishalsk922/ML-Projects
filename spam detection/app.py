import streamlit as st
import pickle
import re
import numpy as np

# PAGE CONFIG 
st.set_page_config(page_title="Spam Detection", layout="centered")

#  CUSTOM CSS 
st.markdown("""
<style>
/* Background */
body {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
}

/* Title */
h1 {
    text-align: center;
    color: #00ffd5;
}

/* Text area */
textarea {
    border-radius: 10px !important;
}

/* Button */
.stButton>button {
    background: linear-gradient(135deg, #00c6ff, #0072ff);
    color: white;
    border-radius: 12px;
    padding: 10px 20px;
    transition: 0.3s;
    font-size: 16px;
}
.stButton>button:hover {
    transform: scale(1.08);
    box-shadow: 0px 0px 15px #00c6ff;
}

/* Result box */
.result-box {
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    font-size: 20px;
    font-weight: bold;
    transition: 0.3s;
}
.result-box:hover {
    transform: scale(1.05);
}

/* Spam */
.spam {
    background: linear-gradient(135deg, #ff416c, #ff4b2b);
    color: white;
}

/* Not Spam */
.ham {
    background: linear-gradient(135deg, #00b09b, #96c93d);
    color: black;
}
</style>
""", unsafe_allow_html=True)

#  LOAD MODEL 
model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

#  TEXT CLEANING 
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

# PREDICTION -
def predict_spam(text):
    text = clean_text(text)
    text_vec = vectorizer.transform([text])
    
    pred = model.predict(text_vec)[0]
    
    # confidence (approx)
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(text_vec)[0]
        confidence = np.max(prob)
    else:
        confidence = 0.9  # fallback
    
    return pred, confidence

# SIDEBAR 
st.sidebar.title("📊 Model Info")
st.sidebar.info("""
Spam Detection using Machine Learning  
- TF-IDF Vectorization  
- Optimized Classifier  
""")

import json
import os

st.sidebar.title("📊 Model Performance")

if os.path.exists("metrics.json"):
    with open("metrics.json") as f:
        metrics = json.load(f)

    st.sidebar.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
    st.sidebar.metric("Precision", f"{metrics['precision']*100:.2f}%")
    st.sidebar.metric("Recall", f"{metrics['recall']*100:.2f}%")

else:
    st.sidebar.warning("Metrics file not found")

# TITLE 
st.title("📩 Spam Detection System")
st.write("Enter a message and check if it's Spam or Not")

#  INPUT 
user_input = st.text_area("✍️ Enter your message")

#  BUTTON 
if st.button("🚀 Analyze Message"):
    
    if user_input.strip() != "":
        
        pred, confidence = predict_spam(user_input)
        
        # Progress bar
        st.progress(int(confidence * 100))
        
        # Metrics
        col1, col2 = st.columns(2)
        col1.metric("Confidence", f"{confidence*100:.2f}%")
        col2.metric("Prediction", "Spam" if pred == 1 else "Not Spam")
        
        # Result box
        if pred == 1:
            st.markdown(f"""
            <div class="result-box spam">
                🚫 SPAM DETECTED <br><br>
                Confidence: {confidence*100:.2f}%
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-box ham">
                ✅ SAFE MESSAGE <br><br>
                Confidence: {confidence*100:.2f}%
            </div>
            """, unsafe_allow_html=True)
    
    else:
        st.warning("⚠️ Please enter a message")

# FOOTER 
st.markdown("---")
st.caption("🚀 Built with Streamlit | ML Project")

import os
import json
import matplotlib.pyplot as plt

st.markdown("---")
st.subheader("📈 Model Accuracy Graph")

if os.path.exists("history.json"):
    with open("history.json") as f:
        history = json.load(f)

    fig, ax = plt.subplots()
    ax.plot(history['accuracy'], label='Train Accuracy')
    ax.plot(history['val_accuracy'], label='Validation Accuracy')
    ax.legend()
    ax.set_xlabel("Epochs")
    ax.set_ylabel("Accuracy")

    st.pyplot(fig)

else:
    st.info("ℹ️ Add history.json to see accuracy graph")