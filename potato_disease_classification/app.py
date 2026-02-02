import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from utils import preprocess_image

st.set_page_config(
    page_title="Potato Disease Classification",
    page_icon="🥔",
    layout="centered"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("disease.h5")

model = load_model()

CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]

st.title("🥔 Potato Disease Classification")
st.write("Upload a potato leaf image to detect disease")

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="🌿 Uploaded Leaf Image",
        use_container_width=True
    )

    processed_image = preprocess_image(image)
    predictions = model.predict(processed_image)

    predicted_class = CLASS_NAMES[int(np.argmax(predictions))]
    confidence = float(np.max(predictions)) * 100

    st.success(f"🩺 Prediction: **{predicted_class}**")
    st.info(f"🔍 Confidence: **{confidence:.2f}%**")
