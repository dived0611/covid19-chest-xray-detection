import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

train_data = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset",
    image_size=(224,224),
    batch_size=32
)


model = models.Sequential([
    layers.Rescaling(1./255, input_shape=(224,224,3)),
    
    layers.Conv2D(32,3,activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(64,3,activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(128,3,activation='relu'),
    layers.MaxPooling2D(),

    layers.Flatten(),

    layers.Dense(128,activation='relu'),
    layers.Dense(3,activation='softmax')
])


model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)