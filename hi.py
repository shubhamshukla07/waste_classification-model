import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from tensorflow.keras.applications.resnet50 import preprocess_input
from PIL import Image
import os
import gdown

MODEL_PATH = 'best_model_tf.keras'
FILE_ID = '1jfr9gX1YhZiEafXq3pVlwQHF6NN-qn-F'
GOOGLE_DRIVE_LINK = f'https://drive.google.com/uc?id={FILE_ID}'

class_names = [
    'cardboard', 'e-waste', 'glass', 'metal', 'organic',
    'paper', 'plastic', 'textile', 'trash'
]

def download_model():
    if not os.path.exists(MODEL_PATH):
        st.write("Model not found locally, downloading...")
        gdown.download(GOOGLE_DRIVE_LINK, MODEL_PATH, quiet=False)
    else:
        st.write("Model already exists locally.")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

def preprocess_image(img):
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    return img_array

def predict(model, img_array):
    preds = model.predict(img_array)
    class_idx = np.argmax(preds, axis=1)[0]
    confidence = preds[0][class_idx]
    return class_names[class_idx], confidence

def main():
    st.title("Waste Classification App")
    st.write("Upload an image and get the waste category prediction!")

    download_model()
    model = load_model()

    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        img = Image.open(uploaded_file)
        st.image(img, caption='Uploaded Image', use_column_width=True)

        img_array = preprocess_image(img)
        class_name, confidence = predict(model, img_array)

        st.write(f"### Prediction: {class_name}")
        st.write(f"Confidence: {confidence:.2%}")

if __name__ == "__main__":
    main()
