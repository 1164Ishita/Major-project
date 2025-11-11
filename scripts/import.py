"""
Test if the model gives different predictions for different images
"""
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
import json

MODEL_PATH = 'model/best_model.h5'
VAL_DIR = 'data/validation'
CLASS_INDICES_PATH = 'model/class_indices.json'

print("=" * 70)
print("TESTING MODEL PREDICTIONS ON REAL IMAGES")
print("=" * 70)

# Load model
print("\n1. Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print(f"✅ Model loaded: {model.input_shape} -> {model.output_shape}")

# Load class order
with open(CLASS_INDICES_PATH, 'r') as f:
    class_indices = json.load(f)
    
class_names = [None] * len(class_indices)
for name, idx in class_indices.items():
    class_names[idx] = name

print(f"\n2. Class order:")
for idx, name in enumerate(class_names):
    print(f"   [{idx}] {name}")

# Load validation data
print(f"\n3. Loading validation images...")
val_datagen = ImageDataGenerator(rescale=1./255)
val_gen = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=(224, 224),
    batch_size=1,
    class_mode='categorical',
    shuffle=True  # Random images
)

print(f"✅ Found {val_gen.samples} validation images")

# Test predictions on 10 random images
print(f"\n4. Testing predictions on 10 random images:")
print("-" * 70)

predictions_seen = set()

for i in range(10):
    # Get one image
    img_batch, label_batch = next(val_gen)
    true_label_idx = np.argmax(label_batch[0])
    true_label = class_names[true_label_idx]
    
    # Predict
    prediction = model.predict(img_batch, verbose=0)
    predicted_idx = np.argmax(prediction[0])
    predicted_label = class_names[predicted_idx]
    confidence = prediction[0][predicted_idx] * 100
    
    # Track unique predictions
    predictions_seen.add(predicted_idx)
    
    # Show result
    correct = "✅" if predicted_idx == true_label_idx else "❌"
    print(f"\nImage {i+1}:")
    print(f"  True label:      [{true_label_idx}] {true_label}")
    print(f"  Predicted:       [{predicted_idx}] {predicted_label} ({confidence:.2f}%) {correct}")
    print(f"  All predictions: {prediction[0]}")

# Analysis
print("\n" + "=" * 70)
print("5. ANALYSIS:")
print("-" * 70)

if len(predictions_seen) == 1:
    print("❌ CRITICAL PROBLEM: Model predicts the SAME class for all images!")
    print("   This means the model is NOT working properly.")
    print("\n   Possible causes:")
    print("   1. Model was not trained properly (stopped too early)")
    print("   2. Model file is corrupted")
    print("   3. All training images were too similar")
    print("\n   Solution:")
    print("   - Retrain the model with: python scripts/train_model.py")
    print("   - Make sure training reaches good accuracy (>70%)")
elif len(predictions_seen) < 3:
    print(f"⚠️  WARNING: Model only predicted {len(predictions_seen)} different classes")
    print("   Model might be undertrained or biased.")
    print("\n   Solution:")
    print("   - Retrain for more epochs")
    print("   - Check class balance in training data")
else:
    print(f"✅ GOOD: Model predicted {len(predictions_seen)} different classes")
    print("   Model appears to be working correctly!")

print("\n" + "=" * 70)