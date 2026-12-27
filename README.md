# MNIST Number Prediction

A deep learning web application that recognizes handwritten digits (0–9) using a Convolutional Neural Network (CNN), built with TensorFlow, Keras and Streamlit.

## Project Overview

The objective of this project is to classify handwritten digits from uploaded images using a trained CNN model. The application displays the predicted digit, confidence score and probability distribution for all 10 classes.

## Features

- Upload handwritten digit images (JPG, JPEG and PNG)
- Automatic grayscale conversion
- Image resizing to 28 × 28 pixels
- Pixel normalization
- CNN-based digit prediction
- Prediction confidence score
- Class-wise probability bar chart
- Sorted probability table

## Tech Stack

- Python
- TensorFlow
- Keras
- Streamlit
- NumPy
- Pandas
- Pillow

## Dataset

The MNIST dataset contains handwritten digits from 0 to 9.

- Training images: 60,000
- Testing images: 10,000
- Image dimensions: 28 × 28 pixels
- Number of classes: 10
- Image type: Grayscale

## Project Workflow

1. Load the MNIST dataset.
2. Preprocess and normalize the images.
3. Build and train the CNN model.
4. Evaluate the trained model.
5. Save the model in `.keras` format.
6. Integrate the model with Streamlit.
7. Upload an image and predict the digit.
