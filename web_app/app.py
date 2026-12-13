
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import os
import cv2

from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_PATH = r"C:\crop-disease-ai"

MODEL_PATH = os.path.join(
    PROJECT_PATH, "models", "best_crop_disease_model.keras"
)

CLASS_PATH = os.path.join(
    PROJECT_PATH, "results", "class_indices.json"
)

# --------------------------------------------------
# 2. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Crop Disease Detection",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 AI-Based Crop Disease Detection")
st.subheader("Rice | Wheat | Sugarcane")

st.write(
    "Upload a crop leaf image to detect possible diseases "
    "using MobileNetV2 and Explainable AI."
)

# --------------------------------------------------
# 3. LOAD MODEL AND CLASS MAPPING
# --------------------------------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_classes():
    with open(CLASS_PATH, "r") as file:
        mapping = json.load(file)

    return [
        name for name, index in
        sorted(mapping.items(), key=lambda item: item[1])
    ]

model = load_model()
class_names = load_classes()

# --------------------------------------------------
# 4. DISEASE INFORMATION
# --------------------------------------------------

def get_disease_info(class_name):

    disease = class_name.split("_", 1)[1]
    crop = class_name.split("_", 1)[0]

    if "Healthy" in disease:
        return (
            f"The {crop} leaf is classified as healthy "
            "by the trained model. Continue regular crop "
            "monitoring and good agricultural practices."
        )

    return (
        f"The model has identified symptoms associated "
        f"with {disease.replace('_', ' ')} in {crop}. "
        "Inspect the crop carefully and consult an "
        "agricultural expert before deciding on treatment."
    )

# --------------------------------------------------
# 5. IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image):

    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image, dtype=np.float32)

    image_array = preprocess_input(image_array)

    image_array = np.expand_dims(image_array, axis=0)

    return image_array

# --------------------------------------------------
# 6. GRAD-CAM IMPLEMENTATION
# --------------------------------------------------

def generate_gradcam(image_array, predicted_index):

    base_model = model.layers[1]
    last_conv_layer = base_model.get_layer("out_relu")

    with tf.GradientTape() as tape:

        conv_outputs = base_model(image_array, training=False)

        feature_extractor = tf.keras.Model(
            inputs=base_model.input,
            outputs=last_conv_layer.output
        )

        conv_outputs = feature_extractor(image_array, training=False)
        tape.watch(conv_outputs)

        x = model.get_layer("global_average_pooling2d")(conv_outputs)
        x = model.get_layer("dropout")(x, training=False)
        predictions = model.get_layer("dense")(x)

        class_score = predictions[:, predicted_index]

    gradients = tape.gradient(class_score, conv_outputs)

    pooled_gradients = tf.reduce_mean(gradients, axis=(1, 2))

    conv_outputs = conv_outputs[0]
    pooled_gradients = pooled_gradients[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
    )

    return heatmap.numpy()

# --------------------------------------------------
# 7. IMAGE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload a rice, wheat or sugarcane leaf image",
    type=["jpg", "jpeg", "png"]
)

# --------------------------------------------------
# 8. PREDICTION
# --------------------------------------------------

if uploaded_file is not None:

    original_image = Image.open(uploaded_file).convert("RGB")

    st.image(
        original_image,
        caption="Uploaded Leaf Image",
        width=350
    )

    if st.button("Detect Crop Disease", type="primary"):

        with st.spinner("Analyzing the leaf image..."):

            image_array = preprocess_image(original_image)

            predictions = model.predict(
                image_array, verbose=0
            )

            predicted_index = int(
                np.argmax(predictions[0])
            )

            confidence = float(
                predictions[0][predicted_index] * 100
            )

            predicted_class = class_names[predicted_index]

            crop_name, disease_name = predicted_class.split(
                "_", 1
            )

            # Display prediction
            st.success("Prediction completed!")

            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Detected Crop",
                    crop_name.capitalize()
                )

            with col2:
                st.metric(
                    "Predicted Disease",
                    disease_name.replace("_", " ")
                )

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            # Disease information
            st.subheader("Disease Information")

            st.write(get_disease_info(predicted_class))

            # Grad-CAM visualization
            st.subheader("Explainable AI - Grad-CAM")

            heatmap = generate_gradcam(
                image_array, predicted_index
            )

            original_array = np.array(original_image)

            heatmap = cv2.resize(
                heatmap,
                (original_array.shape[1],
                 original_array.shape[0])
            )

            heatmap_uint8 = np.uint8(255 * heatmap)

            colored_heatmap = cv2.applyColorMap(
                heatmap_uint8,
                cv2.COLORMAP_JET
            )

            colored_heatmap = cv2.cvtColor(
                colored_heatmap,
                cv2.COLOR_BGR2RGB
            )

            overlay = cv2.addWeighted(
                original_array,
                0.6,
                colored_heatmap,
                0.4,
                0
            )

            col1, col2 = st.columns(2)

            with col1:
                st.image(
                    colored_heatmap,
                    caption="Grad-CAM Heatmap",
                    use_container_width=True
                )

            with col2:
                st.image(
                    overlay,
                    caption="Grad-CAM Overlay",
                    use_container_width=True
                )

            st.caption(
                "Grad-CAM highlights image regions that "
                "contributed to the model's prediction. "
                "It is an explanation aid, not proof of disease."
            )

            st.info(
                "This application is an academic prototype. "
                "Predictions should be verified by an "
                "agricultural expert before taking action."
            )
