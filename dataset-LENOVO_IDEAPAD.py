import tensorflow as tf
from tensorflow.keras import layers
import os

def disable_onednn_opts():
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

def load_datasets(train_dir="Train", val_dir="Validate", test_dir="Test", img_size=(224, 224), batch_size=32):
    # Load datasets
    train_ds = tf.keras.preprocessing.image_dataset_from_directory(train_dir, image_size=img_size, batch_size=batch_size)
    val_ds = tf.keras.preprocessing.image_dataset_from_directory(val_dir, image_size=img_size, batch_size=batch_size)
    test_ds = tf.keras.preprocessing.image_dataset_from_directory(test_dir, image_size=img_size, batch_size=batch_size)

    # Data Augmentation
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.2),
        layers.RandomContrast(0.2),
    ])
    
    normalization_layer = layers.Rescaling(1./255)

    # Combine augmentation and normalization
    train_ds = train_ds.map(lambda x, y: (normalization_layer(data_augmentation(x, training=True)), y))
    val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))
    test_ds = test_ds.map(lambda x, y: (normalization_layer(x), y))

    # Improve pipeline
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, test_ds

# Disable oneDNN custom operations
disable_onednn_opts()
