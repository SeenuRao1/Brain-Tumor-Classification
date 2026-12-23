
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# Page configuration
st.set_page_config(
    page_title="BrainScan AI",
    page_icon="🧠",
    layout="wide"
)

# Load model
MODEL_PATH = "models/brain_tumor_model.keras"

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

# Application title
st.title("🧠 BrainScan AI")
st.subheader("Brain Tumor Classification using MRI Images")

st.write(
    "Upload an MRI image to get an AI-based "
    "image classification result."
)

st.info(
    "Educational demonstration only. "
    "This application cannot diagnose medical conditions."
)

# Check model availability
if not os.path.exists(MODEL_PATH):
    st.error("Model not found! Please train the model first.")
    st.stop()

model = load_model()

# Class names
class_names = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

# Image upload
uploaded_file = st.file_uploader(
    "Upload Brain MRI Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Uploaded MRI Image",
            use_container_width=True
        )

    with col2:
        st.subheader("Classification Result")

        if st.button("Analyze MRI Image", type="primary"):

            with st.spinner("Analyzing image..."):

                img = image.resize((224, 224))
                img_array = np.array(img, dtype=np.float32)
                img_array = np.expand_dims(img_array, axis=0)

                predictions = model.predict(
                    img_array,
                    verbose=0
                )[0]

                predicted_index = int(np.argmax(predictions))
                predicted_class = class_names[predicted_index]
                confidence = float(predictions[predicted_index]) * 100

                st.success("Analysis completed!")

                st.metric(
                    "Predicted Class",
                    predicted_class.upper()
                )

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
                )

                st.subheader("Class Probabilities")

                for name, score in zip(class_names, predictions):
                    st.write(
                        f"{name.upper()}: {score * 100:.2f}%"
                    )
                    st.progress(float(score))

st.divider()

st.caption(
    "BrainScan AI | Deep Learning Project | "
    "TensorFlow + Streamlit"
)
