import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0, MobileNetV2, ResNet50V2 # type: ignore
from tensorflow.keras.models import Sequential, Model # type: ignore
from tensorflow.keras.layers import ( # type: ignore
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout, 
    BatchNormalization, GlobalAveragePooling2D
)
from tensorflow.keras.optimizers import Adam # type: ignore
from tensorflow.keras.regularizers import l2 # type: ignore

# ============================================
# OPTION 1: Your Original Simple CNN (Baseline)
# ============================================
def create_simple_cnn(input_shape=(128, 128, 3), num_classes=6, learning_rate=0.001):
    """
    Original simple CNN architecture.
    Expected accuracy: 20-40% on complex medical images
    """
    model = Sequential([
        # Block 1
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        # Block 2
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),

        # Block 3
        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        
        # Classification Head
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


# ============================================
# OPTION 2: Improved CNN (Better baseline)
# ============================================
def create_improved_cnn(input_shape=(224, 224, 3), num_classes=6, learning_rate=0.001):
    """
    Enhanced CNN with more layers and better regularization.
    Expected accuracy: 40-60% on complex medical images
    
    Improvements:
    - Higher resolution (224x224 instead of 128x128)
    - More convolutional blocks (5 instead of 3)
    - L2 regularization
    - Stronger dropout
    """
    model = Sequential([
        # Block 1
        Conv2D(32, (3, 3), activation='relu', padding='same', 
               kernel_regularizer=l2(0.001), input_shape=input_shape),
        BatchNormalization(),
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.2),

        # Block 2
        Conv2D(64, (3, 3), activation='relu', padding='same', 
               kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.3),

        # Block 3
        Conv2D(128, (3, 3), activation='relu', padding='same', 
               kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.4),

        # Block 4
        Conv2D(256, (3, 3), activation='relu', padding='same', 
               kernel_regularizer=l2(0.001)),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.4),
        
        # Classification Head
        Flatten(),
        Dense(256, activation='relu', kernel_regularizer=l2(0.001)),
        Dropout(0.5),
        Dense(128, activation='relu', kernel_regularizer=l2(0.001)),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


# ============================================
# OPTION 3: Transfer Learning - EfficientNet (RECOMMENDED)
# ============================================
def create_transfer_learning_model(
    base_model_name='efficientnet',
    input_shape=(224, 224, 3), 
    num_classes=6, 
    learning_rate=0.001,
    trainable_base=False
):
    """
    Transfer learning using pre-trained models.
    Expected accuracy: 75-90%+ on medical images
    
    This is THE BEST option for your nail condition detection.
    
    Args:
        base_model_name: 'efficientnet', 'mobilenet', or 'resnet'
        input_shape: Input image dimensions (must be 224x224 for pretrained models)
        num_classes: Number of output classes
        learning_rate: Initial learning rate
        trainable_base: Whether to train base model (set False initially)
    
    Returns:
        Compiled Keras model
    """
    
    # Choose base model
    if base_model_name == 'efficientnet':
        base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape
        )
    elif base_model_name == 'mobilenet':
        base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape
        )
    elif base_model_name == 'resnet':
        base_model = ResNet50V2(
            weights='imagenet',
            include_top=False,
            input_shape=input_shape
        )
    else:
        raise ValueError(f"Unknown base_model_name: {base_model_name}")
    
    # Freeze base model initially
    base_model.trainable = trainable_base
    
    # Build custom classification head
    inputs = base_model.input
    x = base_model.output
    
    # Global pooling instead of Flatten (more efficient)
    x = GlobalAveragePooling2D()(x)
    
    # Dense layers with dropout
    x = Dense(512, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = Dropout(0.5)(x)
    x = BatchNormalization()(x)
    
    x = Dense(256, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = Dropout(0.4)(x)
    x = BatchNormalization()(x)
    
    x = Dense(128, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = Dropout(0.3)(x)
    
    # Output layer
    outputs = Dense(num_classes, activation='softmax')(x)
    
    # Create model
    model = Model(inputs=inputs, outputs=outputs)
    
    # Compile
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.TopKCategoricalAccuracy(k=2, name='top_2_accuracy')]
    )
    
    return model


# ============================================
# HELPER FUNCTION: Unfreeze base model for fine-tuning
# ============================================
def unfreeze_model(model, learning_rate=1e-5):
    """
    Unfreeze the base model for fine-tuning after initial training.
    Use this in Stage 2 of training.
    
    Args:
        model: The trained model
        learning_rate: Lower learning rate for fine-tuning (typically 10x smaller)
    
    Returns:
        Model with unfrozen base layers
    """
    # Unfreeze all layers
    for layer in model.layers:
        layer.trainable = True
    
    # Recompile with lower learning rate
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.TopKCategoricalAccuracy(k=2, name='top_2_accuracy')]
    )
    
    print(f"Model unfrozen. Total trainable parameters: {model.count_params()}")
    return model


# ============================================
# USAGE EXAMPLES
# ============================================
if __name__ == "__main__":
    print("=" * 60)
    print("MODEL ARCHITECTURE COMPARISON")
    print("=" * 60)
    
    # 1. Simple CNN (your original)
    print("\n1. SIMPLE CNN (Baseline)")
    print("-" * 60)
    simple_model = create_simple_cnn(input_shape=(128, 128, 3), num_classes=6)
    simple_model.summary()
    print(f"Total parameters: {simple_model.count_params():,}")
    
    # 2. Improved CNN
    print("\n2. IMPROVED CNN")
    print("-" * 60)
    improved_model = create_improved_cnn(input_shape=(224, 224, 3), num_classes=6)
    print(f"Total parameters: {improved_model.count_params():,}")
    
    # 3. Transfer Learning (RECOMMENDED)
    print("\n3. TRANSFER LEARNING - EfficientNetB0 (RECOMMENDED)")
    print("-" * 60)
    transfer_model = create_transfer_learning_model(
        base_model_name='efficientnet',
        input_shape=(224, 224, 3),
        num_classes=6
    )
    transfer_model.summary()
    print(f"Total parameters: {transfer_model.count_params():,}")
    print(f"Trainable parameters: {sum([tf.size(w).numpy() for w in transfer_model.trainable_weights]):,}")
    
    print("\n" + "=" * 60)
    print("RECOMMENDATION: Use Option 3 (Transfer Learning)")
    print("Expected accuracy improvement: 23% → 75-85%+")
    print("=" * 60)