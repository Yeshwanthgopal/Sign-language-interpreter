"""
Train a lightweight GRU model on specific WLASL words using pre-extracted
MediaPipe landmarks from the MuteMotion dataset.

Uses GRU instead of LSTM for clean TFLite conversion.
"""

import json
import numpy as np
import os
import sys

# ---- Configuration ----
WLASL_DATA_DIR = os.path.join(os.path.dirname(__file__), 'wlasl_data')
OUTPUT_MODEL_PATH = os.path.join(os.path.dirname(__file__), 'wlasl_model.onnx')
OUTPUT_LABELS_PATH = os.path.join(os.path.dirname(__file__), 'wlasl_labels.json')

# Words we want to train on for conversational ASL
TARGET_WORDS = [
    'how', 'you', 'what', 'name', 'my', 'your',
    'good', 'morning', 'please', 'help', 'want', 'need',
    'like', 'love', 'sorry', 'happy', 'sad', 'yes', 'no',
    'hello', 'bye', 'fine', 'friend', 'where', 'who', 'why',
    'eat', 'drink', 'water', 'food',
]

SEQUENCE_LENGTH = 30  # Fixed frame count
EPOCHS = 80
BATCH_SIZE = 8


def load_data():
    """Load WLASL parsed data and landmarks."""
    print("Loading WLASL metadata...")
    with open(os.path.join(WLASL_DATA_DIR, 'WLASL_parsed_data.json'), 'r') as f:
        metadata = json.load(f)

    print("Loading landmarks (2.5GB file)...")
    landmarks_path = os.path.join(WLASL_DATA_DIR, 'landmarks_V1.npz')
    landmarks_archive = np.load(landmarks_path, allow_pickle=True)

    return metadata, landmarks_archive


def normalize_sequence(landmarks, target_length):
    """Normalize a variable-length sequence to fixed length via interpolation."""
    frames = landmarks.shape[0]
    if frames == target_length:
        return landmarks
    
    # Use temporal interpolation instead of simple truncation/padding
    # This preserves the motion pattern regardless of signing speed
    indices = np.linspace(0, frames - 1, target_length).astype(int)
    return landmarks[indices]


def augment_sequence(seq):
    """Apply data augmentation to increase training samples."""
    augmented = []
    
    # Original
    augmented.append(seq)
    
    # Add slight noise
    noise = seq + np.random.normal(0, 0.01, seq.shape).astype(np.float32)
    augmented.append(noise)
    
    # Time-stretch: slightly faster (use fewer frames, re-interpolated)
    fast_indices = np.linspace(0, len(seq) - 1, int(len(seq) * 0.85)).astype(int)
    fast = seq[fast_indices]
    fast_resampled = normalize_sequence(fast, SEQUENCE_LENGTH)
    augmented.append(fast_resampled)
    
    # Time-stretch: slightly slower
    slow_indices = np.linspace(0, len(seq) - 1, min(int(len(seq) * 1.15), len(seq))).astype(int)
    slow = seq[slow_indices]
    slow_resampled = normalize_sequence(slow, SEQUENCE_LENGTH)
    augmented.append(slow_resampled)
    
    # Mirror horizontally (flip x-coordinates)
    mirrored = seq.copy()
    mirrored[:, :, 0] = 1.0 - mirrored[:, :, 0]  # Flip x
    augmented.append(mirrored)
    
    return augmented


def filter_and_prepare_data(metadata, landmarks_archive):
    """Filter for target words and prepare training data."""
    label_to_idx = {word: idx for idx, word in enumerate(TARGET_WORDS)}

    X_sequences = []
    y_labels = []
    skipped = 0

    print(f"\nFiltering for {len(TARGET_WORDS)} target words...")

    for i, item in enumerate(metadata):
        gloss = item.get('gloss', '')
        if gloss not in label_to_idx:
            continue

        key = str(i)
        if key not in landmarks_archive:
            skipped += 1
            continue

        landmarks = landmarks_archive[key]

        if landmarks is None or len(landmarks) == 0:
            skipped += 1
            continue

        # Expected shape: (frames, 180, 3)
        if len(landmarks.shape) != 3 or landmarks.shape[1] != 180 or landmarks.shape[2] != 3:
            skipped += 1
            continue

        frames = landmarks.shape[0]
        if frames < 5:  # Too short to be useful
            skipped += 1
            continue

        # Replace NaN with 0
        landmarks = np.nan_to_num(landmarks, nan=0.0).astype(np.float32)

        # Normalize to fixed length using temporal interpolation
        seq = normalize_sequence(landmarks, SEQUENCE_LENGTH)

        # Apply data augmentation
        augmented_seqs = augment_sequence(seq)

        for aug_seq in augmented_seqs:
            # Flatten: (30, 180, 3) -> (30, 540)
            seq_flat = aug_seq.reshape(SEQUENCE_LENGTH, -1).astype(np.float32)
            X_sequences.append(seq_flat)
            y_labels.append(label_to_idx[gloss])

    print(f"  Total samples (with augmentation): {len(X_sequences)}")
    print(f"  Skipped: {skipped}")

    if len(X_sequences) == 0:
        print("ERROR: No valid samples found!")
        sys.exit(1)

    X = np.array(X_sequences, dtype=np.float32)
    y = np.array(y_labels, dtype=np.int32)

    # Print per-word counts
    print("\n  Per-word sample counts (with augmentation):")
    for word, idx in sorted(label_to_idx.items(), key=lambda x: x[1]):
        count = np.sum(y == idx)
        print(f"    {word}: {count}")

    return X, y, label_to_idx


def build_and_train_model(X, y, num_classes):
    """Build and train a GRU model (TFLite-compatible)."""
    import tensorflow as tf
    from tensorflow import keras
    from sklearn.model_selection import train_test_split

    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\nTraining set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    print(f"Input shape per sample: {X_train.shape[1:]}")
    print(f"Number of classes: {num_classes}")

    # Build model using GRU (converts cleanly to TFLite unlike LSTM)
    model = keras.Sequential([
        keras.layers.Input(shape=(SEQUENCE_LENGTH, X.shape[2])),
        # Batch normalization on input
        keras.layers.BatchNormalization(),
        # First GRU layer
        keras.layers.GRU(128, return_sequences=True),
        keras.layers.Dropout(0.4),
        # Second GRU layer
        keras.layers.GRU(64, return_sequences=False),
        keras.layers.Dropout(0.4),
        # Dense layers
        keras.layers.Dense(128, activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    # Compute class weights to handle imbalanced classes
    from sklearn.utils.class_weight import compute_class_weight
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weight_dict = dict(enumerate(class_weights))

    # Train with learning rate scheduling
    print("\n--- Training ---")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weight_dict,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor='val_accuracy', patience=15, restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6
            ),
        ]
    )

    val_loss, val_acc = model.evaluate(X_val, y_val)
    print(f"\nFinal validation accuracy: {val_acc:.4f}")

    return model


def export_to_onnx(model, label_to_idx):
    """Export the trained model: save as SavedModel for ONNX conversion."""
    import tensorflow as tf

    print("\nSaving model...")
    
    # Save as SavedModel for tf2onnx CLI conversion
    saved_model_dir = os.path.join(os.path.dirname(__file__), '_saved_model_tmp')
    model.export(saved_model_dir)
    print(f"  Saved SavedModel: {saved_model_dir}")
    
    # Also save as .keras for backup
    keras_path = os.path.join(os.path.dirname(__file__), 'wlasl_model.keras')
    model.save(keras_path)
    print(f"  Saved Keras model: {keras_path}")

    # Save label mapping (idx -> word)
    idx_to_label = {str(v): k for k, v in label_to_idx.items()}
    with open(OUTPUT_LABELS_PATH, 'w') as f:
        json.dump(idx_to_label, f, indent=2)
    print(f"  Saved labels: {OUTPUT_LABELS_PATH}")
    
    # Now convert to ONNX via command line
    import subprocess
    print("\nConverting SavedModel to ONNX...")
    result = subprocess.run(
        [sys.executable, '-m', 'tf2onnx.convert',
         '--saved-model', saved_model_dir,
         '--output', OUTPUT_MODEL_PATH,
         '--opset', '13'],
        capture_output=True, text=True, timeout=120
    )
    
    if result.returncode == 0 and os.path.exists(OUTPUT_MODEL_PATH):
        size_kb = os.path.getsize(OUTPUT_MODEL_PATH) / 1024
        print(f"  Saved ONNX model: {OUTPUT_MODEL_PATH} ({size_kb:.1f} KB)")
    else:
        print(f"  ONNX conversion output: {result.stderr[-500:]}")
        print(f"  Return code: {result.returncode}")


def main():
    print("=" * 60)
    print("  WLASL Conversational ASL Model Trainer v2")
    print("  (GRU + Augmentation + Temporal Interpolation)")
    print("=" * 60)

    metadata, landmarks_archive = load_data()
    X, y, label_to_idx = filter_and_prepare_data(metadata, landmarks_archive)
    model = build_and_train_model(X, y, len(TARGET_WORDS))
    export_to_onnx(model, label_to_idx)

    print("\n" + "=" * 60)
    print("  DONE! Model trained and exported.")
    print(f"  Model: {OUTPUT_MODEL_PATH}")
    print(f"  Labels: {OUTPUT_LABELS_PATH}")
    print("=" * 60)


if __name__ == '__main__':
    main()
