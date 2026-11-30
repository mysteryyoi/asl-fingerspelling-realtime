from keras import Model, Input
from keras.layers import (
    Conv2D, MaxPool2D, Dense,
    BatchNormalization, ReLU, Rescaling,
    Flatten
)

image_size = 64
NUM_CLASSES = 29

inp = Input(shape=(image_size, image_size, 3), name="input_layer_1")
x = Rescaling(1/255.0)(inp)

# Block 1
x = Conv2D(64, 3, padding="same", kernel_initializer="he_normal")(x)
x = BatchNormalization()(x); x = ReLU()(x)
x = Conv2D(64, 3, padding="same", kernel_initializer="he_normal")(x)
x = BatchNormalization()(x); x = ReLU()(x)
x = MaxPool2D()(x)

# Block 2
x = Conv2D(128, 3, padding="same", kernel_initializer="he_normal")(x)
x = BatchNormalization()(x); x = ReLU()(x)
x = Conv2D(128, 3, padding="same", kernel_initializer="he_normal")(x)
x = BatchNormalization()(x); x = ReLU()(x)
x = MaxPool2D()(x)

# Block 3
x = Conv2D(256, 3, padding="same", kernel_initializer="he_normal")(x)
x = BatchNormalization()(x); x = ReLU()(x)
x = Conv2D(256, 3, padding="same", kernel_initializer="he_normal")(x)
x = BatchNormalization()(x); x = ReLU()(x)
x = MaxPool2D()(x)

# ✅ THIS is what your weights expect
x = Dense(700, kernel_initializer="he_normal")(x)   # (None, 8, 8, 700)
x = BatchNormalization()(x); x = ReLU()(x)

x = Flatten()(x)                                    # (None, 44800)
out = Dense(NUM_CLASSES, activation="softmax", kernel_initializer="glorot_normal")(x)

model2 = Model(inp, out)
model2.summary()

MODEL_PATH = "ASL_detector_CNN.h5"
model2.load_weights(MODEL_PATH)
print("✅ weights loaded")
model2.save("asl_cnn_full.keras")
print("✅ saved asl_cnn_full.keras")

