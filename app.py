import streamlit as st
import onnxruntime as ort
from PIL import Image
import numpy as np
from scipy.special import softmax
import os

# --- Configuration (edit these to reuse for any model) ---
MODEL_PATH = 'my_model.onnx'
CLASS_NAMES_PATH = 'class_names.txt'
IMG_HEIGHT = 250
IMG_WIDTH = 250

# --- Loaders ---
@st.cache_resource
def load_model():
    return ort.InferenceSession(MODEL_PATH)

@st.cache_resource
def load_class_names():
    if not os.path.exists(CLASS_NAMES_PATH):
        st.error(f"Class names file not found: {CLASS_NAMES_PATH}")
        st.stop()
    with open(CLASS_NAMES_PATH, 'r') as f:
        return [line.strip() for line in f if line.strip()]

def preprocess(image: Image.Image) -> np.ndarray:
    img = image.convert('RGB').resize((IMG_WIDTH, IMG_HEIGHT))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)  # (1, H, W, 3)

def predict(session, img_array: np.ndarray, class_names: list):
    inp_name = session.get_inputs()[0].name
    raw = session.run(None, {inp_name: img_array})[0][0]
    scores = softmax(raw)
    idx = int(np.argmax(scores))
    return class_names[idx], float(scores[idx]) * 100

# --- App ---
session = load_model()
class_names = load_class_names()

st.title("Image Classification App")
st.write("Upload an image and the model will predict its class!")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "bmp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_container_width=True)
    st.write("Classifying...")

    img_array = preprocess(image)
    predicted_class, confidence = predict(session, img_array, class_names)

    st.success(f"This image most likely belongs to **{predicted_class}** with a **{confidence:.2f}%** confidence.")
else:
    st.info("Awaiting image upload.")
