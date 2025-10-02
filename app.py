import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

model = tf.keras.models.load_model("mnist_model.keras")

st.title("Handwritten Digit Recognition")

uploaded_file = st.file_uploader("Upload a 28x28 image", type=["png","jpg"])

if uploaded_file:
    import cv2
    import PIL.Image as Image

    img = Image.open(uploaded_file).convert("L").resize((28,28))
    img_arr = np.array(img) / 255.0
    prediction = model.predict(img_arr.reshape(1,28,28))
    st.write(f"Predicted Digit: {np.argmax(prediction)}")
    st.image(img, caption="Uploaded Image")
