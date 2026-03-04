# ==========================================
# IMPORTS
# ==========================================
import streamlit as st
import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
from PIL import Image

# ==========================================
# LOAD MODEL
# ==========================================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("digit_model.h5")

model = load_model()

# ==========================================
# PREPROCESS FUNCTION
# ==========================================
def preprocess_image(image):

    image = np.array(image)

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Blur
    blur = cv2.GaussianBlur(gray, (5,5), 0)

    # Threshold (digit white, background black)
    _, thresh = cv2.threshold(
        blur, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Find contours
    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return None, thresh

    # Largest contour
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)

    digit = thresh[y:y+h, x:x+w]

    # Resize to 20x20
    digit = cv2.resize(digit, (20,20))

    # Create blank 28x28 image
    new_img = np.zeros((28,28), dtype=np.uint8)
    new_img[4:24, 4:24] = digit

    # Normalize
    new_img = new_img / 255.0

    new_img = new_img.reshape(1,28,28,1)

    return new_img, thresh

# ==========================================
# PREDICTION
# ==========================================
def predict(image):

    prediction = model.predict(image, verbose=0)
    digit = np.argmax(prediction)
    confidence = np.max(prediction)

    return digit, confidence, prediction

# ==========================================
# HORIZONTAL CHART
# ==========================================
def show_chart(prediction):

    probs = prediction[0]
    digits = list(range(10))

    plt.figure()
    plt.barh(digits, probs)
    plt.xlabel("Probability")
    plt.ylabel("Digit")
    plt.title("Prediction Probabilities")
    plt.yticks(digits)

    st.pyplot(plt)

# ==========================================
# MAIN APP
# ==========================================
def main():

    st.title("🧠 Digit Recognition (Upload Only)")

    uploaded_file = st.file_uploader(
        "Upload a handwritten digit image",
        type=["jpg","jpeg","png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file)

        st.image(image, caption="Original Image", use_column_width=True)

        processed, thresh = preprocess_image(image)

        if processed is None:
            st.error("No digit detected. Try again.")
            return

        st.image(thresh, caption="Threshold Image", use_column_width=True)

        digit, confidence, prediction = predict(processed)

        st.success(f"Predicted Digit: {digit}")
        st.info(f"Confidence: {confidence*100:.2f}%")

        show_chart(prediction)


if __name__ == "__main__":
    main()