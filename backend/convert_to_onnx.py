"""Convert the trained WLASL Keras model to ONNX format."""
import tensorflow as tf
import tf2onnx
import numpy as np
import os

MODEL_DIR = os.path.dirname(__file__)
SAVED_MODEL_DIR = os.path.join(MODEL_DIR, '_saved_model_tmp')
ONNX_PATH = os.path.join(MODEL_DIR, 'wlasl_model.onnx')

# Rebuild and load the model
print("Loading saved model...")

# We need to rebuild the model from scratch since we cleaned up
# Let's just re-export it from the SavedModel
if not os.path.exists(SAVED_MODEL_DIR):
    print("SavedModel directory not found. Re-training required.")
    # Actually let's just load the keras model and re-save
    # First, rebuild the exact architecture
    from tensorflow import keras
    
    SEQUENCE_LENGTH = 30
    INPUT_DIM = 540  # 180 landmarks * 3 coords
    NUM_CLASSES = 30
    
    model = keras.Sequential([
        keras.layers.Input(shape=(SEQUENCE_LENGTH, INPUT_DIM)),
        keras.layers.BatchNormalization(),
        keras.layers.GRU(128, return_sequences=True),
        keras.layers.Dropout(0.4),
        keras.layers.GRU(64, return_sequences=False),
        keras.layers.Dropout(0.4),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
    # Force build
    model.predict(np.zeros((1, SEQUENCE_LENGTH, INPUT_DIM), dtype=np.float32))
    print("ERROR: Cannot load weights without SavedModel. Please re-run training first.")
    exit(1)

print(f"Converting SavedModel at {SAVED_MODEL_DIR} to ONNX...")

# Convert using tf2onnx
import subprocess
result = subprocess.run([
    'python', '-m', 'tf2onnx.convert',
    '--saved-model', SAVED_MODEL_DIR,
    '--output', ONNX_PATH,
    '--opset', '13'
], capture_output=True, text=True)

print("STDOUT:", result.stdout[-500:] if result.stdout else "")
print("STDERR:", result.stderr[-500:] if result.stderr else "")

if result.returncode == 0:
    size_kb = os.path.getsize(ONNX_PATH) / 1024
    print(f"\nSuccess! ONNX model saved: {ONNX_PATH} ({size_kb:.1f} KB)")
else:
    print(f"\nConversion failed with exit code {result.returncode}")
