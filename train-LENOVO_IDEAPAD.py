import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger
from model_architecture import build_model
from dataset import load_datasets
import time

# Track total training time
start_time = time.time()

print("\n🚀 Loading datasets...")
train_ds, val_ds, test_ds = load_datasets()
print("✅ Datasets loaded successfully!")

print("\n🧠 Building the model...")
model = build_model()
model.summary()

# Callbacks
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    min_lr=1e-6,
    verbose=1
)

checkpoint = ModelCheckpoint(
    filepath='best_model_vgg19_lstm.h5',
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

csv_logger = CSVLogger("training_log.csv", append=True)

print("\n🟢 Starting training...\n")

try:
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        callbacks=[early_stopping, reduce_lr, checkpoint, csv_logger],
        verbose=1
    )
except KeyboardInterrupt:
    print("\n⛔ Training interrupted by user.")
except Exception as e:
    print(f"\n❌ Error during training: {e}")

# Evaluate the model
print("\n🔍 Evaluating on test set...")
loss, accuracy = model.evaluate(test_ds, verbose=1)
print(f"\n✅ Test Accuracy: {accuracy * 100:.2f}%")

# Save final model
model.save("final_real_fake_classifier_vgg19_lstm.h5")
print("💾 Final model saved as 'final_real_fake_classifier_vgg19_lstm.h5'")

# Report time
end_time = time.time()
print(f"\n⏱️ Total training time: {(end_time - start_time)/60:.2f} minutes")
