import os
import cv2  # type: ignore
import numpy as np  # type: ignore
import tensorflow as tf  # type: ignore
from tensorflow.keras.applications import MobileNetV2  # type: ignore
from tensorflow.keras.models import Model  # type: ignore
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization  # type: ignore
from tensorflow.keras.utils import to_categorical  # type: ignore
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint  # type: ignore
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # type: ignore
from sklearn.model_selection import train_test_split # type: ignore
from sklearn.utils import class_weight # type: ignore
from typing import Any

dataset_dir = 'dataset'
img_size = 128 

# Auto-detect classes from dataset folder names (only those containing images)
classes = sorted([d for d in os.listdir(dataset_dir)
                  if os.path.isdir(os.path.join(dataset_dir, d)) 
                  and len([f for f in os.listdir(os.path.join(dataset_dir, d)) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]) > 0])

print(f"Found {len(classes)} classes: {classes}")

# Save the class names so app.py can read them
with open('classes.txt', 'w') as f:
    for c in classes:
        f.write(c + '\n')

X: list[Any] = []
y: list[int] = []

print("\nLoading dataset...")
for idx, class_name in enumerate(classes):
    class_dir = os.path.join(dataset_dir, class_name)
    image_count: int = 0
    for img_name in os.listdir(class_dir):
        img_path = os.path.join(class_dir, img_name)
        img = cv2.imread(img_path)
        if img is not None:
            # Grayscale for robustness, then stacked to 3 channels to maintain compatibility
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = cv2.merge([gray, gray, gray])
            
            # --- Square Padding (Crucial to avoid distortion) ---
            h, w = img.shape[:2]
            side = max(h, w)
            pad_img = np.zeros((side, side, 3), dtype=np.uint8)
            pad_img[(side-h)//2 : (side-h)//2 + h, (side-w)//2 : (side-w)//2 + w] = img
            img = pad_img
            
            img = cv2.resize(img, (img_size, img_size))
            X.append(img)
            y.append(idx)
            image_count += 1
    print(f"  [{idx + 1:2d}/{len(classes)}] {class_name}: {image_count} images")

if len(X) == 0:
    print("Error: No images found.")
    exit(1)

X_arr = np.array(X, dtype='float32') / 255.0
y_arr = np.array(y)
y_cat = to_categorical(y_arr, num_classes=len(classes))

# Split into train and validation sets
X_train, X_val, y_train, y_val = train_test_split(X_arr, y_cat, test_size=0.2, stratify=y_arr, random_state=42)

# Calculate class weights for imbalance handling
weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_arr),
    y=y_arr
)
class_weight_dict = {i: float(w) for i, w in enumerate(weights)}
print("\nClass weights applied for imbalance:")
for i, w in enumerate(weights):
    print(f"  {classes[i]}: {w:.2f}")

print(f"\nX_train shape: {X_train.shape}")
print(f"X_train range: [{X_train.min()}, {X_train.max()}]")
print(f"y_train (first 10): {np.argmax(y_train[:10], axis=1)}")

# ─── Data Augmentation ──────────────────────────────────────────────────────
# Keeping it very subtle for debugging
datagen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.05,
    height_shift_range=0.05,
    zoom_range=0.05,
    fill_mode='nearest'
)

# ─── Simplified CNN for Baseline ───────────────────────────────────────────
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten # type: ignore

def build_model(num_classes):
    model = tf.keras.Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
        MaxPooling2D((2, 2)),
        
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])
    return model

model = build_model(len(classes))
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
              loss='categorical_crossentropy', metrics=['accuracy'])

# Callbacks
callbacks = [
    EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-6, verbose=1),
    ModelCheckpoint('sign_model_best.h5', monitor='val_accuracy', save_best_only=True, verbose=1)
]

print("\n--- Training Baseline CNN ---")
model.fit(datagen.flow(X_train, y_train, batch_size=32),
          epochs=100,
          validation_data=(X_val, y_val),
          callbacks=callbacks,
          class_weight=class_weight_dict)

model.save('sign_model.h5')
print(f"\nModel trained and saved successfully!")
