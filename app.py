
import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model


# Page configuration
st.set_page_config(
    page_title="MNIST Number Prediction",
    page_icon="🔢",
    layout="centered"
)


# Load trained model
@st.cache_resource
def load_cnn_model():
    model_path = Path(__file__).parent / "mnist_cnn_model.keras"

    if not model_path.exists():
        st.error("Model file not found!")
        st.stop()

    return load_model(str(model_path), compile=False)

    # return load_model("mnist_cnn_model.keras")


model = load_cnn_model()


# Class labels
class_names = [str(i) for i in range(10)]


# Application heading
st.title("MNIST Number Prediction")

st.write("Upload a handwritten digit (0–9) to predict the number using a CNN model")


# Upload image
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    # Read image
    image = Image.open(uploaded_file).convert("RGB")

    # Display original image
    st.image(image, caption="Uploaded Image", width=250)

    # Predict button
    if st.button("Predict"):

        # Convert image to grayscale
        img = ImageOps.grayscale(image)

        # Resize image
        img = img.resize((28, 28))

        # Convert image to NumPy array
        img_array = np.array(img, dtype=np.float32)

        # Normalize pixel values
        img_array = img_array / 255.0

        # Add batch and channel dimensions
        img_array = img_array.reshape(1, 28, 28, 1)

        # Make prediction
        prediction = model.predict(img_array, verbose=0)

        # Find predicted class
        predicted_class = np.argmax(prediction[0])

        # Calculate confidence
        confidence = np.max(prediction[0]) * 100

        # Display predicted class
        st.success(
            f"Predicted Class: {class_names[predicted_class]}"
        )

        # Display confidence
        st.write(f"Confidence: {confidence:.2f}%")

        st.progress(float(confidence / 100))


        # Calculate probabilities for all classes
        probabilities = prediction[0] * 100

        # Create DataFrame
        result_df = pd.DataFrame({
            "Class": class_names,
            "Probability (%)": probabilities
        })

        # Sort probabilities in descending order
        result_df = result_df.sort_values(
            by="Probability (%)",
            ascending=False
        )

        # Display class probabilities
        st.subheader("Class Probabilities")

        st.bar_chart(
            result_df.set_index("Class")
        )

        # Display probability table
        st.dataframe(
            result_df,
            hide_index=True,
            use_container_width=True
        )
