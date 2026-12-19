import tensorflow as tf
import numpy as np

# Load trained model
model = tf.keras.models.load_model("Water the Plant.keras")

# Class names in alphabetical order
class_names = ["dog", "wet"]

# Input image
image_path =input("Enter the image: ")

# Load and resize image
img = tf.keras.utils.load_img(
    image_path,
    target_size=(224, 224)
)

# Convert image to array
img_array = tf.keras.utils.img_to_array(img)

# Add batch dimension
img_array = np.expand_dims(img_array, axis=0)

# Predict
prediction = model.predict(img_array, verbose=0)[0][0]

# Display result
if prediction >= 0.5:
    predicted_class = "wet"
    confidence = prediction * 100
else:
    predicted_class = "dry"
    confidence = (1 - prediction) * 100

#Watering the plant based on the prediction
if predicted_class=="dry":
    print("Water the plant")
else:
    print("Water is sufficient")