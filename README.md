Project 8: Plant Disease Detection using CNN

Internship: AI/ML Internship – Tamizhan Skills RISE

Objective:
The objective of this project is to develop a Convolutional Neural Network (CNN) model to detect plant diseases from leaf images. The project provides a user-friendly Streamlit interface that allows users to upload a plant leaf image and get an accurate disease prediction. It helps in early identification of plant diseases, potentially improving agricultural yield and crop health.

Tools and Technologies Used:
- Python
- TensorFlow / Keras
- NumPy
- Pillow (PIL)
- Streamlit
- ImageDataGenerator (Keras)

Dataset:
  - Name: PlantVillage Leaf Image Dataset
  - Source: Provided locally in the dataset/ folder
  - Structure:
  - dataset/train/ — Training images sorted by class folders
  - dataset/test/ — Testing images sorted by class folders
  - Number of Classes:15

Project Files:
- train_model.py: Trains a CNN model using the PlantVillage dataset and saves it as plant_disease_model.h5.
- app.py: Streamlit-based web app that loads the trained model and predicts the disease from an uploaded leaf image.
- model/plant_disease_model.h5: Trained CNN model file.
- dataset/train/ and dataset/test/: Directory structure for training and testing data respectively.

Model Architecture:
The CNN model consists of the following layers:
- Conv2D (32 filters, 3x3, ReLU) → MaxPooling2D
- Conv2D (64 filters, 3x3, ReLU) → MaxPooling2D
- Conv2D (128 filters, 3x3, ReLU) → MaxPooling2D
- Flatten
- Dropout (0.5)
- Dense (128 units, ReLU)
- Dense (number of classes, Softmax)

Training Details:
- Input Size: 150x150 pixels
- Epochs: 15
- Batch Size: 32
- Optimizer: Adam
- Loss Function: Categorical Crossentropy
- Augmentation: Rotation, Zoom, Horizontal Flip
- Final Test Accuracy: Approximately: 97.70%

How to Run:

1. Train the Model:
To train the CNN model using the dataset:

python train_model.py

> This will save the best model as model/plant_disease_model.h5

2. Launch the Web App:

 To start the Streamlit interface for disease prediction:

  streamlit run app.py

Upload a leaf image and get the predicted disease label.

Requirements:

Install required libraries using pip:

 tensorflow 
 numpy 
 pillow 
 streamlit

Output Samples:

 test_accuracy.png: Screenshot of terminal output showing test accuracy.
 prediction_interface.png: Streamlit app screenshot with uploaded leaf and predicted disease label.

Submitted By:

Name: Riya Janday
College: Parul University
Course: B.Tech CSE with specialization in AI
Project Number: 8
Project Title: Plant Disease Detection using CNN