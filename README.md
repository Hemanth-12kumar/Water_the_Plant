# 🌱 Water the Plant Based on Soil Moisture Image Using TensorFlow

## 📌 Project Overview

The **Water the Plant Based on Soil Moisture Image** project is an AI-powered plant monitoring system that uses image processing and Deep Learning with TensorFlow to identify soil moisture conditions from images.

The system analyzes an image of soil and predicts its moisture condition. Based on the prediction, it provides a recommendation on whether the plant needs watering.

The main objective is to reduce water wastage, improve plant health, and support smart irrigation through Artificial Intelligence.

## 🎯 Objectives

- Detect soil moisture conditions using images.
- Train a Deep Learning model using TensorFlow.
- Classify soil conditions based on visual appearance.
- Recommend whether the plant needs water.
- Reduce unnecessary watering.
- Demonstrate the application of AI in smart agriculture.

## ⚙️ Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- OpenCV
- Matplotlib
- Streamlit (if used for the web interface)

## 🧠 Machine Learning Approach

The project uses Deep Learning and image classification.

### Workflow

1. Collect soil images.
2. Preprocess and resize images.
3. Normalize image pixel values.
4. Train a TensorFlow image classification model.
5. Evaluate model performance.
6. Upload a new soil image.
7. Predict the soil moisture condition.
8. Generate a watering recommendation.

## 🔄 Project Workflow
       Soil Image
            |
            v
     Image Preprocessing
            |
            v
    TensorFlow Model
            |
            v
   Moisture Classification
            |
       +----+----+
       |         |
       v         v
      Dry       Wet
       |         |
       v         v
  Water Plant  No Need
               to Water

## 📂 Project Structure
Water-The-Plant/
│
├── dataset/
│   ├── dry/
│   └── wet/
│
├── model/
│   └── soil_moisture_model.keras
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
└── images/
```

*Note: Adjust this structure to match your actual project files.*

## 🚀 Installation and Setup

### 1. Clone the Repository
git clone https://github.com/hemanth-12kumar/Water_the_Plant.git
### 2. Navigate to the Project
cd Water-The-Plant
### 3. Install Dependencies
pip install -r requirements.txt

### 4. Run the Application

If using Streamlit:
streamlit run app.py

## 📊 Expected Output

The application accepts an image of soil and displays:

- Uploaded soil image.
- Predicted soil moisture class.
- Model prediction confidence.
- Watering recommendation.

Example:

| Prediction | Recommendation |
| Dry soil | Water the plant |
| Wet soil | No need to water |
| Moderate moisture | Monitor soil condition |


GitHub: https://github.com/hemanth-12kumar

## ⭐ Support

If you find this project useful, consider giving the repository a ⭐ on GitHub.


**Built with Python, TensorFlow, and Deep Learni
