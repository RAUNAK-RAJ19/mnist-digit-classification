Real-Time Digit Classification using CNN
A Deep Learning project that classifies handwritten digits (0-9) using a Convolutional Neural Network (CNN). This application offers two modes of interaction: uploading a static image or using a live webcam feed for real-time predictions.

🚀 Features
High Accuracy: Trained on the MNIST dataset using a multi-layer CNN.

Real-Time Detection: Uses OpenCV to process live video frames and predict digits on the fly.

Image Upload: Support for .jpg, .png, and .jpeg files for static classification.

Preprocessing Pipeline: Automatic grayscale conversion, Gaussian blurring, and thresholding to improve prediction accuracy.


🛠️ Tech Stack
Language: Python

Deep Learning: TensorFlow / Keras

Computer Vision: OpenCV

Data Analysis: NumPy, Pandas

Visualization: Matplotlib


├── models/               # Saved .h5 or .keras model files
├── data/                 # Dataset or sample images
├── src/
│   ├── train.py          # Script to train the CNN model
│   ├── predict.py        # Utility functions for preprocessing
│   └── app.py            # Main application (Gradio/Streamlit or Script)
├── requirements.txt      # List of dependencies
└── README.md


🧠 Model Architecture
The model uses a sequential CNN approach:

Convolutional Layer: 32 filters, 3x3 kernel, ReLU activation.

Pooling Layer: 2x2 Max Pooling.

Dropout: To prevent overfitting.

Dense Layers: Fully connected layers leading to a Softmax output of 10 units.
