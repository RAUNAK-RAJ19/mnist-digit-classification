import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

# ===============================
# LOAD TRAINED MODEL
# ===============================
model = tf.keras.models.load_model("digit_model.h5")

# ===============================
# PREPROCESS FUNCTION
# ===============================
def preprocess_image(frame):

    # Convert BGR (OpenCV) to RGB
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Convert to PIL
    image = Image.fromarray(frame)

    # Convert to grayscale
    image = image.convert("L")

    # Resize to MNIST size
    image = image.resize((28, 28))

    # Convert to numpy
    image = np.array(image)

    # Invert colors (important for white background)
    image = cv2.bitwise_not(image)

    # Normalize
    image = image / 255.0

    # Reshape for CNN
    image = image.reshape(1, 28, 28, 1)

    return image


# ===============================
# START WEBCAM
# ===============================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Cannot access camera")
    exit()

print("Press 'C' to capture and predict")
print("Press 'Q' to quit")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame")
        break

    cv2.imshow("Live Camera - Press C to Capture", frame)

    key = cv2.waitKey(1)

    # Capture image
    if key & 0xFF == ord('c'):

        processed = preprocess_image(frame)

        prediction = model.predict(processed, verbose=0)

        digit = np.argmax(prediction)
        confidence = np.max(prediction)

        print(f"\nPredicted Digit: {digit}")
        print(f"Confidence: {confidence*100:.2f}%")

        # Show prediction on frame
        cv2.putText(
            frame,
            f"Digit: {digit} ({confidence*100:.1f}%)",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Prediction Result", frame)
        cv2.waitKey(2000)  # Show result for 2 seconds

    # Quit
    if key & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()