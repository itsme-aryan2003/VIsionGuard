import tensorflow as tf
from tensorflow.keras import layers, models

def build_model():
    # Load and configure VGG19 base model
    base_model = tf.keras.applications.VGG19(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    base_model.trainable = False  # Freeze base layers
    print("VGG19 Model loaded successfully")
    print(f"Number of layers in VGG19: {len(base_model.layers)}")

    # Create model architecture
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = base_model(inputs, training=False)
    x = layers.Reshape((x.shape[1]*x.shape[2], x.shape[3]))(x)  # Reshape for LSTM
    x = layers.LSTM(256, return_sequences=False)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model
