import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import matplotlib.pyplot as plt
import json

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="X-Ray", layout="centered")

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
body {
    background-color: #0e1117;
}

/* Button */
.stButton>button {
    background-color: #4CAF50;
    color: white;
    border-radius: 10px;
    transition: 0.3s;
}
.stButton>button:hover {
    background-color: #45a049;
    transform: scale(1.05);
}

/* Prediction Box */
.pred-box {
    padding: 20px;
    border-radius: 15px;
    background: linear-gradient(135deg, #1f4037, #99f2c8);
    color: black;
    font-weight: bold;
    text-align: center;
    font-size: 18px;
    transition: 0.3s;
}
.pred-box:hover {
    transform: scale(1.05);
}

/* Title */
h1 {
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.title("🧠 About")
st.sidebar.info("Model to detect COVID, Normal, and Viral Pneumonia from Chest X-rays.")

st.sidebar.markdown("### 📌 Instructions")
st.sidebar.write("1. Upload X-ray image")
st.sidebar.write("2. Wait for prediction")
st.sidebar.write("3. View results & charts")

# ---------------- LOAD MODEL ----------------
model = load_model("xray_model.h5")

classes = ['Covid', 'Normal', 'Viral Pneumonia']

# ---------------- MAIN TITLE ----------------
st.title("🩺 Chest X-Ray Disease Detection")
st.write("Upload an X-ray image to detect disease using Deep Learning")

# ---------------- FILE UPLOAD ----------------
file = st.file_uploader("📤 Upload X-ray Image", type=["jpg","png","jpeg"])

if file:
    img = Image.open(file).convert('RGB')

    st.image(img, width=400, caption="Uploaded Image")

    # ---------------- PREPROCESS ----------------
    img_resized = img.resize((224,224))
    img_array = np.array(img_resized)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    # ---------------- PREDICTION ----------------
    pred = model.predict(img_array)
    idx = np.argmax(pred)
    confidence = pred[0]
    max_conf = np.max(confidence)

    # ---------------- METRICS ----------------
    col1, col2 = st.columns(2)
    col1.metric("Prediction", classes[idx])
    col2.metric("Confidence", f"{max_conf*100:.2f}%")

    # ---------------- PROGRESS BAR ----------------
    st.progress(int(max_conf * 100))

    # ---------------- PREDICTION BOX ----------------
    st.markdown(f"""
    <div class="pred-box">
        Prediction: {classes[idx]} <br><br>
        Confidence: {max_conf*100:.2f}%
    </div>
    """, unsafe_allow_html=True)

    # ---------------- CONFIDENCE BAR CHART ----------------
    st.subheader("📊 Prediction Confidence")

    fig, ax = plt.subplots()
    ax.bar(classes, confidence)
    ax.set_ylabel("Confidence")
    ax.set_xlabel("Classes")

    st.pyplot(fig)

# ---------------- TRAINING ACCURACY GRAPH ----------------
import os
import json

st.subheader("📈 Model Training Accuracy")

if os.path.exists("history.json"):
    with open("history.json") as f:
        history = json.load(f)

    fig2, ax2 = plt.subplots()
    ax2.plot(history['accuracy'], label='Train Accuracy')
    ax2.plot(history['val_accuracy'], label='Validation Accuracy')
    ax2.legend()
    ax2.set_xlabel("Epochs")
    ax2.set_ylabel("Accuracy")

    st.pyplot(fig2)

else:
    st.info("ℹ️ Training graph not available. Add history.json to project folder.")