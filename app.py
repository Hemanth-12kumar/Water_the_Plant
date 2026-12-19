import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
st.set_page_config(
    page_title="Water the plant",
    page_icon="🌱",
    layout="centered"
)
#Loading trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("Water_the_Plant.keras")
model=load_model()

#UI
st.title("Water the plant")
st.write("Upload an image")
st.divider()

upload_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if upload_file is not None:

    # Step 1: Create image variable
    image = Image.open(upload_file).convert("RGB")

    # Step 2: Display image
    st.image(
        image,
        caption="Uploaded image",
        width="stretch"
    )

    # Step 3: Predict
if st.button("Predict Image"):

        image = image.resize((224, 224))

        img_array = np.array(image)
        img_array = img_array / 255.0

        img_array = np.expand_dims(img_array, axis=0)

        prediction =model.predict(img_array, verbose=0)[0][0]

        # Display result
        if prediction >= 0.5:
            predicted_class = "wet"
            confidence = prediction * 100
        else:
            predicted_class = "dry"
            confidence = (1 - prediction) * 100

#Watering the plant based on the prediction
        if predicted_class=="dry":
            result="Water the plant"
        else:
            result="Water is sufficient"
        # --------------------------------
        # Display Output
        # --------------------------------

        st.success("Prediction Completed!")

        st.subheader("Prediction Result")

        st.write("Predicted Class:", predicted_class)
        st.write(result)

        st.metric(
            label="Confidence",
            value=f"{confidence:.2f}%"
        )

        st.progress(float(confidence / 100))

else:

    st.info("Please upload an image to begin.")



