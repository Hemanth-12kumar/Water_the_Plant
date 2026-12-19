#Handling class imbalance
import tensorflow as tf
import matplotlib.pyplot as plt
augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomContrast(0.1)
])
#Image Parameters 
IMAGE_SIZE=(224,224)
BATCH_SIZE=32
#Load training dataset
train_ds=tf.keras.utils.image_dataset_from_directory(
    r"C:\ML PROJECTS\ML PROJECT\train\train",
    validation_split=0.32,
    subset="training",
    seed=42,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)
#Load validation dataset
val_ds=tf.keras.utils.image_dataset_from_directory(
    r"C:\ML PROJECTS\ML PROJECT\train\train",
    validation_split=0.32,
    subset="validation",
    seed=42,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)
print("Classes:",train_ds.class_names)

#Building a CNN Model
model = tf.keras.Sequential([

    # Normalize pixels from 0-255 to 0-1
    tf.keras.layers.Rescaling(1./255,
                              input_shape=(224,224, 3)),

    # First convolution block
    tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Second convolution block
    tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Third convolution block
    tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Classification layers
    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation="relu"),

    tf.keras.layers.Dropout(0.5),

    # Binary output
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.summary()

#Compiling the model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

#Training the model
history=model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10
)

#Evaluate the model
loss,accuracy=model.evaluate(val_ds)
print("Validation Loss:",loss)
print("Validation Accuarcy:",accuracy*100,"%")

#Visualing  the model performance using matplotlib
plt.plot(history.history["accuracy"],label="Training Accuracy")
plt.plot(history.history["val_accuracy"],label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("CNN Model Accuracy")
plt.show()
plt.legend()
#Loss graph
plt.plot(history.history["loss"],label="Training Loss")
plt.plot(history.history["val_loss"],label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("CNN Model Accuracy")
plt.show()
plt.legend()

#Saving the model
model.save("Water_the_Plant.keras")
print("Model Saved Successfully")