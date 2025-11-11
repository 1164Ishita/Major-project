import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.optimizers import Adam

#function to build and compile a CNN model

def create_cnn_model(input_shape=(128, 128, 3), num_classes=6, learning_rate=0.001):
    # Initialize the model
    model = Sequential([
        # ----- Block 1 -----
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        # ----- Block 2 -----
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        # ----- Block 3 -----
        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
         # ----- Classification Head -----
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),  # prevents overfitting
        Dense(num_classes, activation='softmax')  # 6 output probabilities
    ])
    # ----- Compile the model -----
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model