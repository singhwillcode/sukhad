import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import os
import matplotlib.pyplot as plt

# 1. Setup Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.join(BASE_DIR, '../../data/eyes')
train_dir = os.path.join(base_dir, 'train')
val_dir = os.path.join(base_dir, 'val')
test_dir = os.path.join(base_dir, 'test')

# Check if directories exist
if not os.path.exists(train_dir):
    print(f"Error: {train_dir} not found.")
    exit()

# 2. Data Generators (Augmentation for Robustness)
BATCH_SIZE = 32
IMG_SIZE = (64, 64)

# Rescaling is mandatory. Augmentation helps with webcam variability.
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_test_datagen = ImageDataGenerator(rescale=1./255)

print("Loading Data...")
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    color_mode='grayscale' # Using grayscale for efficiency and robustness to color temp
)

validation_generator = val_test_datagen.flow_from_directory(
    val_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    color_mode='grayscale'
)

# 3. Model Architecture (CNN)
model = Sequential([
    # Block 1
    Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 1)),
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
    
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5), # prevent overfitting
    Dense(1, activation='sigmoid') # Binary classification
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.summary()

# 4. Training
print("Starting Training...")
callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ModelCheckpoint(os.path.join(BASE_DIR, '../../models/drowsiness_model.h5'), monitor='val_loss', save_best_only=True)
]

history = model.fit(
    train_generator,
    epochs=20,
    validation_data=validation_generator,
    callbacks=callbacks
)

# 5. Evaluation
print("Evaluating on Test Set (if available)...")
if os.path.exists(test_dir):
    test_generator = val_test_datagen.flow_from_directory(
        test_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        color_mode='grayscale',
        shuffle=False
    )
    loss, accuracy = model.evaluate(test_generator)
    print(f"Test Accuracy: {accuracy*100:.2f}%")
else:
    print("Test directory not found, skipping final evaluation.")

# Save final model just in case
model.save(os.path.join(BASE_DIR, '../../models/drowsiness_model_final.h5'))
print("Training Complete. Model saved.")
