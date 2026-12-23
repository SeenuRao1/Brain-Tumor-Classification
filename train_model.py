import os

# TensorFlow DLL Fix (Windows)
os.add_dll_directory(r"C:\Windows\System32")

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# 1. Dataset paths
TRAIN_DIR = "dataset/Training"
TEST_DIR = "dataset/Testing"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 5

# 2. Load training dataset
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=42
)

# 3. Load testing dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

class_names = train_ds.class_names
print("Classes:", class_names)

# 4. Improve data loading performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

# 5. Data augmentation
augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.1)
])

# 6. MobileNetV2 base model
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

# 7. Build classification model
inputs = layers.Input(shape=(224, 224, 3))
x = augmentation(inputs)
x = layers.Rescaling(1./127.5, offset=-1)(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(
    len(class_names),
    activation="softmax"
)(x)

model = models.Model(inputs, outputs)

# 8. Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# 9. Save best model
os.makedirs("models", exist_ok=True)

callbacks = [
    ModelCheckpoint(
        "models/brain_tumor_model.keras",
        save_best_only=True,
        monitor="val_accuracy",
        mode="max"
    ),
    EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True
    )
]

# 10. Train
history = model.fit(
    train_ds,
    validation_data=test_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# 11. Evaluate
loss, accuracy = model.evaluate(test_ds)

print("Test Accuracy:", round(accuracy * 100, 2), "%")
print("Training completed!")
print("Model saved in models/brain_tumor_model.keras")