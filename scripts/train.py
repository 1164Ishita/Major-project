"""
train_model.py
---------------------------------
This script trains the CNN model for Nail Fungus Detection.

Steps:
1. Load and visualize dataset
2. Preprocess images (augmentation + normalization)
3. Load CNN model from architecture.py
4. Train and save the model
5. Plot accuracy and loss curves
"""

# -----------------------------
# Import libraries
# -----------------------------

import os
import random
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import tensorflow as tf
# -----------------------------
# Add project root to sys.path for imports
# -----------------------------
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.new_architecture import create_cnn_model  # Fixed import
from tensorflow.keras.preprocessing.image import ImageDataGenerator # type: ignore



# Step 1: Define dataset paths

train_dir = os.path.join(PROJECT_ROOT, 'data', 'train')
val_dir   = os.path.join(PROJECT_ROOT, 'data', 'validation')




# Step 2: Visualize few training images

def visualize_samples(train_dir):
    classes = os.listdir(train_dir)
    plt.figure(figsize=(12, 8))

    for i, class_name in enumerate(classes):
        class_path = os.path.join(train_dir, class_name)
        sample_image = random.choice(os.listdir(class_path))
        img_path = os.path.join(class_path, sample_image)
        img = mpimg.imread(img_path)

        plt.subplot(2, 3, i + 1)
        plt.imshow(img)
        plt.title(class_name)
        plt.axis("off")

    plt.suptitle("Sample Images from Training Dataset", fontsize=16)
    plt.tight_layout()
    plt.show()

# Uncomment the next line to visualize dataset before training
# visualize_samples(train_dir)

# -----------------------------
# Step 3: Data Preprocessing & Augmentation
# -----------------------------
train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical'
)

print("\n✅ Dataset loaded successfully!")
print("Class indices:", train_generator.class_indices)
print(f"Training samples: {train_generator.samples}")
print(f"Validation samples: {val_generator.samples}")

# -----------------------------
# Step 4: Load CNN Model
# -----------------------------
input_shape = (128, 128, 3)
num_classes = 6

model = create_cnn_model(input_shape=input_shape, num_classes=num_classes)
model.summary()

# -----------------------------
# Step 5: Train the Model
# -----------------------------
EPOCHS = 5

# Optional: Early stopping
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint # type: ignore

early_stop = EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)
checkpoint = ModelCheckpoint(os.path.join(PROJECT_ROOT, 'model', 'best_model.h5'), save_best_only=True)

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    callbacks=[early_stop, checkpoint]
)

# -----------------------------
# Step 6: Save the Model
# -----------------------------
model.save("model/nail_fungus_cnn.h5")
print("\n✅ Model training complete! Saved as 'model/nail_fungus_cnn.h5'.")

# -----------------------------
# Step 7: Visualize Accuracy & Loss
# -----------------------------
plt.figure(figsize=(12, 5))

# Accuracy plot
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy', color='green')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color='orange')
plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss', color='red')
plt.plot(history.history['val_loss'], label='Validation Loss', color='blue')
plt.title('Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()
