"""
train_model.py
---------------------------------
This script trains the CNN model for Nail Condition Detection.

UPGRADES:
✓ Transfer learning with EfficientNetB0 (75-85% accuracy expected)
✓ Two-stage training (frozen → fine-tuning)
✓ Class weight handling for imbalanced data
✓ Better augmentation for real-world images
✓ 224x224 input size for better feature extraction
✓ Easy toggle between simple CNN and transfer learning

Steps:
1. Load and visualize dataset
2. Preprocess images (augmentation + normalization)
3. Load model (Simple CNN OR Transfer Learning)
4. Train with two-stage approach
5. Save best model
6. Plot accuracy and loss curves
"""

# -----------------------------
# Import libraries
# -----------------------------
import os
import random
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

# -----------------------------
# Add project root to sys.path
# -----------------------------
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Import model creation functions
try:
    # Try to import from improved_model.py (new transfer learning models)
    from model.new_architecture import (
        create_simple_cnn,
        create_improved_cnn, 
        create_transfer_learning_model,
        unfreeze_model
    )
    IMPROVED_MODEL_AVAILABLE = True
    print("✅ Using improved_model.py (transfer learning available)")
except ImportError:
    # Fallback to original architecture
    from model.cnn_architecture import create_cnn_model
    IMPROVED_MODEL_AVAILABLE = False
    print("⚠️  improved_model.py not found. Using cnn_architecture.py only")
    print("   Transfer learning will not be available.")

# ============================================
# CONFIGURATION - CHANGE THESE!
# ============================================
CONFIG = {
    # Model Selection
    'USE_TRANSFER_LEARNING': True,  # ← SET TO True FOR BETTER ACCURACY!
    'BASE_MODEL': 'efficientnet',   # Options: 'efficientnet', 'mobilenet', 'resnet'
    
    # Image Settings (automatically adjusted based on model type)
    'IMG_SIZE': 224,  # 224 for transfer learning, 128 for simple CNN
    'BATCH_SIZE': 32,
    
    # Training Settings
    'EPOCHS_STAGE1': 10,  # Train classification head only (or full training for simple CNN)
    'EPOCHS_STAGE2': 20,  # Fine-tune entire model (only for transfer learning)
    'LEARNING_RATE_STAGE1': 0.001,
    'LEARNING_RATE_STAGE2': 0.00001,
    
    # Early Stopping
    'PATIENCE': 5,
    'MIN_DELTA': 0.001,
    
    # Paths
    'TRAIN_DIR': os.path.join(PROJECT_ROOT, 'data', 'train'),
    'VAL_DIR': os.path.join(PROJECT_ROOT, 'data', 'validation'),
    'MODEL_SAVE_PATH': os.path.join(PROJECT_ROOT, 'model', 'best_model.h5'),
}

# Number of classes
NUM_CLASSES = 6

# Adjust settings if transfer learning not available
if CONFIG['USE_TRANSFER_LEARNING'] and not IMPROVED_MODEL_AVAILABLE:
    print("\n⚠️  WARNING: Transfer learning requested but improved_model.py not found!")
    print("   Falling back to simple CNN.")
    CONFIG['USE_TRANSFER_LEARNING'] = False
    CONFIG['IMG_SIZE'] = 128

# Auto-adjust image size based on model type
if not CONFIG['USE_TRANSFER_LEARNING']:
    CONFIG['IMG_SIZE'] = 128  # Simple CNN uses 128x128

print("\n" + "=" * 70)
print("🚀 NAIL CONDITION DETECTION - TRAINING SCRIPT")
print("=" * 70)
print(f"\n📋 Configuration:")
print(f"  Model Type: {'Transfer Learning (' + CONFIG['BASE_MODEL'] + ')' if CONFIG['USE_TRANSFER_LEARNING'] else 'Simple CNN'}")
print(f"  Image Size: {CONFIG['IMG_SIZE']}x{CONFIG['IMG_SIZE']}")
print(f"  Batch Size: {CONFIG['BATCH_SIZE']}")
if CONFIG['USE_TRANSFER_LEARNING']:
    print(f"  Epochs: Stage1={CONFIG['EPOCHS_STAGE1']}, Stage2={CONFIG['EPOCHS_STAGE2']}")
else:
    print(f"  Epochs: {CONFIG['EPOCHS_STAGE1']}")
print("=" * 70)


# ============================================
# Step 1: Visualize Sample Images
# ============================================
def visualize_samples(train_dir):
    """Display sample images from each class"""
    classes = sorted(os.listdir(train_dir))
    plt.figure(figsize=(14, 8))

    for i, class_name in enumerate(classes):
        class_path = os.path.join(train_dir, class_name)
        
        if not os.path.isdir(class_path):
            continue
            
        images = [f for f in os.listdir(class_path) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if not images:
            continue
            
        sample_image = random.choice(images)
        img_path = os.path.join(class_path, sample_image)
        
        try:
            img = mpimg.imread(img_path)
            plt.subplot(2, 3, i + 1)
            plt.imshow(img)
            plt.title(class_name, fontsize=10, fontweight='bold')
            plt.axis("off")
        except Exception as e:
            print(f"Could not load {img_path}: {e}")

    plt.suptitle("Sample Images from Training Dataset", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('training_samples.png', dpi=150, bbox_inches='tight')
    print("\n📸 Sample images saved to: training_samples.png")
    plt.show()

# Visualize samples (optional - uncomment to see)
# visualize_samples(CONFIG['TRAIN_DIR'])


# ============================================
# Step 2: Data Preprocessing & Augmentation
# ============================================
print("\n📂 Loading dataset...")

# Enhanced augmentation for better generalization
train_datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.efficientnet.preprocess_input,
    rotation_range=30,          # Increased rotation
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.7, 1.3],  # Handle different lighting
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(preprocessing_function=tf.keras.applications.efficientnet.preprocess_input)

train_generator = train_datagen.flow_from_directory(
    CONFIG['TRAIN_DIR'],
    target_size=(CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE']),
    batch_size=CONFIG['BATCH_SIZE'],
    class_mode='categorical',
    shuffle=True
)

val_generator = val_datagen.flow_from_directory(
    CONFIG['VAL_DIR'],
    target_size=(CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE']),
    batch_size=CONFIG['BATCH_SIZE'],
    class_mode='categorical',
    shuffle=False
)

print("\n✅ Dataset loaded successfully!")
print(f"  Training samples: {train_generator.samples}")
print(f"  Validation samples: {val_generator.samples}")
print(f"  Classes found: {train_generator.num_classes}")
print(f"  Class indices: {train_generator.class_indices}")


# ============================================
# Step 3: Calculate Class Weights (Handle Imbalance)
# ============================================
print("\n⚖️  Calculating class weights...")

class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(train_generator.classes),
    y=train_generator.classes
)
class_weight_dict = dict(enumerate(class_weights))

print("\n  Class weights (to handle imbalance):")
for class_idx, weight in class_weight_dict.items():
    class_name = list(train_generator.class_indices.keys())[class_idx]
    sample_count = np.sum(train_generator.classes == class_idx)
    print(f"    {class_name:30s}: {weight:.3f} (samples: {sample_count})")


# ============================================
# Step 4: Create Model
# ============================================
print(f"\n🧠 Creating model...")

input_shape = (CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE'], 3)

if CONFIG['USE_TRANSFER_LEARNING'] and IMPROVED_MODEL_AVAILABLE:
    # ===== TRANSFER LEARNING MODEL =====
    print(f"  Using transfer learning with {CONFIG['BASE_MODEL']}")
    
    model = create_transfer_learning_model(
        base_model_name=CONFIG['BASE_MODEL'],
        input_shape=input_shape,
        num_classes=NUM_CLASSES,
        learning_rate=CONFIG['LEARNING_RATE_STAGE1'],
        trainable_base=False  # Freeze base initially
    )
    
else:
    # ===== SIMPLE CNN MODEL =====
    print("  Using simple CNN (baseline model)")
    
    if IMPROVED_MODEL_AVAILABLE:
        # Use the improved simple CNN if available
        model = create_simple_cnn(
            input_shape=input_shape,
            num_classes=NUM_CLASSES,
            learning_rate=CONFIG['LEARNING_RATE_STAGE1']
        )
    else:
        # Use original architecture from cnn_architecture.py
        model = create_cnn_model(
            input_shape=input_shape,
            num_classes=NUM_CLASSES,
            learning_rate=CONFIG['LEARNING_RATE_STAGE1']
        )

# Display model summary
model.summary()
print(f"\n  Total parameters: {model.count_params():,}")
trainable_params = sum([tf.size(w).numpy() for w in model.trainable_weights])
print(f"  Trainable parameters: {trainable_params:,}")


# ============================================
# Step 5: Setup Callbacks
# ============================================
os.makedirs(os.path.dirname(CONFIG['MODEL_SAVE_PATH']), exist_ok=True)

callbacks = [
    # Save best model
    ModelCheckpoint(
        filepath=CONFIG['MODEL_SAVE_PATH'],
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    ),
    
    # Stop if no improvement
    EarlyStopping(
        monitor='val_accuracy',
        patience=CONFIG['PATIENCE'],
        min_delta=CONFIG['MIN_DELTA'],
        restore_best_weights=True,
        verbose=1
    ),
    
    # Reduce learning rate on plateau
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1
    )
]


# ============================================
# Step 6: TRAINING
# ============================================

if CONFIG['USE_TRANSFER_LEARNING'] and IMPROVED_MODEL_AVAILABLE:
    # ===== TWO-STAGE TRAINING =====
    
    # ----- STAGE 1: Train classification head only -----
    print("\n" + "=" * 70)
    print("🎯 STAGE 1: Training classification head (base frozen)")
    print("=" * 70)
    
    history_stage1 = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=CONFIG['EPOCHS_STAGE1'],
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1
    )
    
    best_val_acc_stage1 = max(history_stage1.history['val_accuracy'])
    print(f"\n✅ Stage 1 completed!")
    print(f"   Best validation accuracy: {best_val_acc_stage1:.4f} ({best_val_acc_stage1*100:.2f}%)")
    
    # ----- STAGE 2: Fine-tune entire model -----
    print("\n" + "=" * 70)
    print("🔥 STAGE 2: Fine-tuning entire model (base unfrozen)")
    print("=" * 70)
    
    # Unfreeze and recompile with lower learning rate
    model = unfreeze_model(model, learning_rate=CONFIG['LEARNING_RATE_STAGE2'])
    
    history_stage2 = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=CONFIG['EPOCHS_STAGE2'],
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1
    )
    
    best_val_acc_stage2 = max(history_stage2.history['val_accuracy'])
    print(f"\n✅ Stage 2 completed!")
    print(f"   Final validation accuracy: {best_val_acc_stage2:.4f} ({best_val_acc_stage2*100:.2f}%)")
    
    # Combine histories for plotting
    combined_history = {
        'accuracy': history_stage1.history['accuracy'] + history_stage2.history['accuracy'],
        'val_accuracy': history_stage1.history['val_accuracy'] + history_stage2.history['val_accuracy'],
        'loss': history_stage1.history['loss'] + history_stage2.history['loss'],
        'val_loss': history_stage1.history['val_loss'] + history_stage2.history['val_loss']
    }
    epochs_stage1 = len(history_stage1.history['accuracy'])
    
else:
    # ===== SINGLE-STAGE TRAINING (Simple CNN) =====
    print("\n" + "=" * 70)
    print("🎯 Training simple CNN model")
    print("=" * 70)
    
    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=CONFIG['EPOCHS_STAGE1'],
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1
    )
    
    best_val_acc = max(history.history['val_accuracy'])
    print(f"\n✅ Training completed!")
    print(f"   Best validation accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    
    combined_history = history.history
    epochs_stage1 = None


# ============================================
# Step 7: Save Model
# ============================================
# Also save final model (not just best)
final_model_path = CONFIG['MODEL_SAVE_PATH'].replace('.h5', '_final.h5')
model.save(final_model_path)
print(f"\n💾 Models saved:")
print(f"   Best model: {CONFIG['MODEL_SAVE_PATH']}")
print(f"   Final model: {final_model_path}")


# ============================================
# Step 8: Plot Training History
# ============================================
print("\n📊 Generating training plots...")

plt.figure(figsize=(14, 5))

# Accuracy plot
plt.subplot(1, 2, 1)
plt.plot(combined_history['accuracy'], label='Train Accuracy', color='green', linewidth=2)
plt.plot(combined_history['val_accuracy'], label='Validation Accuracy', color='orange', linewidth=2)

# Add vertical line for stage transition
if epochs_stage1 is not None:
    plt.axvline(x=epochs_stage1, color='red', linestyle='--', alpha=0.7, 
                label='Fine-tuning starts', linewidth=2)

plt.title('Model Accuracy', fontsize=14, fontweight='bold')
plt.xlabel('Epochs', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(combined_history['loss'], label='Train Loss', color='red', linewidth=2)
plt.plot(combined_history['val_loss'], label='Validation Loss', color='blue', linewidth=2)

# Add vertical line for stage transition
if epochs_stage1 is not None:
    plt.axvline(x=epochs_stage1, color='red', linestyle='--', alpha=0.7, 
                label='Fine-tuning starts', linewidth=2)

plt.title('Model Loss', fontsize=14, fontweight='bold')
plt.xlabel('Epochs', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
print("   Saved to: training_history.png")
plt.show()


# ============================================
# Step 9: Final Evaluation
# ============================================
print("\n" + "=" * 70)
print("📈 FINAL RESULTS")
print("=" * 70)

best_model = tf.keras.models.load_model(CONFIG['MODEL_SAVE_PATH'])

# Evaluate model (handle different number of metrics)
eval_results = best_model.evaluate(val_generator, verbose=0)

# Unpack results based on number of metrics
if isinstance(eval_results, list):
    val_loss = eval_results[0]
    val_acc = eval_results[1]
    if len(eval_results) > 2:
        val_top2_acc = eval_results[2]
    else:
        val_top2_acc = None
else:
    val_loss = eval_results
    val_acc = None
    val_top2_acc = None

print(f"\n🎯 Best Model Performance:")
print(f"   Validation Loss: {val_loss:.4f}")
if val_acc is not None:
    print(f"   Validation Accuracy: {val_acc:.4f} ({val_acc*100:.2f}%)")
if val_top2_acc is not None:
    print(f"   Top-2 Accuracy: {val_top2_acc:.4f} ({val_top2_acc*100:.2f}%)")

# Performance-based recommendations
if val_acc is not None and val_acc < 0.40:
    print("\n⚠️  Accuracy is low (<40%). Recommendations:")
    if not CONFIG['USE_TRANSFER_LEARNING']:
        print("   1. ✨ SET USE_TRANSFER_LEARNING=True (biggest improvement!)")
    print("   2. Run analyze_dataset.py to check class imbalance")
    print("   3. Collect more training data (aim for 300+ per class)")
    print("   4. Check data quality (blurry/mislabeled images?)")
elif val_acc is not None and val_acc < 0.70:
    print("\n⚠️  Moderate accuracy (40-70%). Recommendations:")
    if not CONFIG['USE_TRANSFER_LEARNING']:
        print("   1. ✨ Try USE_TRANSFER_LEARNING=True")
    else:
        print("   1. Train for more epochs (EPOCHS_STAGE1=30, EPOCHS_STAGE2=20)")
        print("   2. Try different base model (mobilenet or resnet)")
    print("   3. Add more training data")
    print("   4. Check for severe class imbalance")
else:
    if val_acc is not None:
        print("\n✅ Good accuracy (>70%)! Model is ready for testing.")
        print("   Consider training a bit longer if you want to reach 85%+")
    else:
        print("\n✅ Training completed successfully!")

print("\n" + "=" * 70)
print("✨ TRAINING COMPLETE!")
print("=" * 70)
print("\nNext steps:")
print("  1. Run test_model.py to evaluate on test set")
print("  2. Run analyze_dataset.py to check class distribution")
print("  3. Run predict.py to test on new images")
print("=" * 70)