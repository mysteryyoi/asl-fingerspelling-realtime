from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import numpy as np

# Encode labels
encoder = LabelEncoder()
y_int = encoder.fit_transform(labels_array)
y_cat = tf.keras.utils.to_categorical(y_int)

# Save class names
np.save('classes.npy', encoder.classes_)
print(f"Saved classes: {encoder.classes_}")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat,
    test_size=0.2,
    stratify=y_cat,
    random_state=42
)

# Model architecture
model = Sequential([
    # Input layer (63 features)
    Dense(128, activation='relu', input_shape=(63,)),
    BatchNormalization(),  # Stabilizes training
    Dropout(0.4),  # Regularization

    # Hidden Layer 1
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),

    # Hidden Layer 2
    Dense(128, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),

    # Output layer (Number of classes)
    Dense(len(encoder.classes_), activation='softmax')
])

# Compile model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Callbacks
callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-5,
        verbose=1
    )
]

print("Training started...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=100,  # Large number, early stopping will stop automatically
    batch_size=64,
    callbacks=callbacks,
    verbose=1
)

# Save final model
model.save('model.h5')
print("Model saved as 'model.h5'")
