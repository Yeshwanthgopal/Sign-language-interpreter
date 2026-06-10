import os
import cv2
import json
import numpy as np
import mediapipe as mp
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

print("="*60)
print("  Unified Custom Multi-Class ASL Trainer (PyTorch LSTM)")
print("="*60)

# Configuration
SEQUENCE_LENGTH = 30
MAX_SAMPLES = 800
LANDMARK_DIM = 42 * 3 # 126
EPOCHS = 80
BATCH_SIZE = 16

CLASSES = ["other", "how_are_you", "want", "you"]
LABEL_MAP = {c: i for i, c in enumerate(CLASSES)}

X_data = []
y_data = []

# --- 1. MEDIA PIPE SETUP FOR LOCAL VIDEOS ---
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

base_opts = mp_python.BaseOptions(model_asset_path="hand_landmarker.task")
opts = mp_vision.HandLandmarkerOptions(
    base_options=base_opts,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    running_mode=mp_vision.RunningMode.IMAGE
)
landmarker = mp_vision.HandLandmarker.create_from_options(opts)

def extract_landmarks(frame):
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result = landmarker.detect(mp_img)
    
    frame_lm = np.zeros((42, 3), dtype=np.float32)
    if result.hand_landmarks:
        for i, hand_lms in enumerate(result.hand_landmarks):
            if i >= 2: break
            handedness = result.handedness[i][0].category_name.lower()
            offset = 0 if handedness == 'left' else 21
            for j, lm in enumerate(hand_lms):
                frame_lm[offset + j] = [lm.x, lm.y, lm.z]
    return frame_lm



def normalize_sequence(landmarks, target_length):
    frames = landmarks.shape[0]
    if frames == target_length: return landmarks
    indices = np.linspace(0, frames - 1, target_length).astype(int)
    return landmarks[indices]

def normalize_wrist(seq):
    seq = seq.copy()
    for t in range(seq.shape[0]):
        if np.any(seq[t, 0]): seq[t, :21] -= seq[t, 0]
        if np.any(seq[t, 21]): seq[t, 21:] -= seq[t, 21]
    return seq

def augment_sequence(seq):
    augmented = [seq]
    noise = seq + np.random.normal(0, 0.005, seq.shape).astype(np.float32)
    augmented.append(noise)
    
    # Random shift
    shift = np.random.uniform(-0.05, 0.05, (1, 1, 3))
    shifted = seq + shift
    augmented.append(shifted.astype(np.float32))
    
    # Scale
    scale = np.random.uniform(0.9, 1.1)
    scaled = seq * scale
    augmented.append(scaled.astype(np.float32))
    
    return augmented

# --- 2. LOAD HOW_ARE_YOU FROM LOCAL VIDEO ---
print("\n[HOW_ARE_YOU] Processing local video...")
cap = cv2.VideoCapture("how_are_you.mp4")
raw_seq = []
if cap.isOpened():
    while True:
        ret, frame = cap.read()
        if not ret: break
        raw_seq.append(extract_landmarks(frame))
    cap.release()
    
    if len(raw_seq) > 5:
        base_seq = normalize_sequence(np.array(raw_seq), SEQUENCE_LENGTH)
        base_seq = normalize_wrist(base_seq)
        
        # Heavily augment to reach MAX_SAMPLES
        how_are_you_samples = []
        for _ in range(MAX_SAMPLES // 4):
            how_are_you_samples.extend(augment_sequence(base_seq))
            
        for seq in how_are_you_samples[:MAX_SAMPLES]:
            X_data.append(seq.reshape(SEQUENCE_LENGTH, LANDMARK_DIM))
            y_data.append(LABEL_MAP["how_are_you"])
        print(f"  -> Generated {len(how_are_you_samples[:MAX_SAMPLES])} samples for 'how_are_you'")
else:
    print("  [WARN] how_are_you.mp4 not found!")

# --- 3. LOAD WANT & YOU FROM WLASL DATASET ---
wlasl_dir = os.path.join(os.path.dirname(__file__), 'wlasl_data')
wlasl_metadata_path = os.path.join(wlasl_dir, 'WLASL_parsed_data.json')
wlasl_landmarks_path = os.path.join(wlasl_dir, 'landmarks_V1.npz')

if os.path.exists(wlasl_metadata_path) and os.path.exists(wlasl_landmarks_path):
    print("\n[WLASL] Loading massive dataset...")
    with open(wlasl_metadata_path, 'r') as f:
        metadata = json.load(f)
    landmarks_archive = np.load(wlasl_landmarks_path, allow_pickle=True)
    
    for target_word in ["want", "you"]:
        print(f"[{target_word.upper()}] Extracting from WLASL...")
        extracted_samples = []
        
        for i, item in enumerate(metadata):
            if item.get('gloss', '') == target_word:
                key = str(i)
                if key in landmarks_archive:
                    lm = landmarks_archive[key]
                    if lm is not None and len(lm.shape) == 3 and lm.shape[1] == 180:
                        # Extract ONLY hands (first 42 landmarks)
                        hands_only = lm[:, 0:42, :]
                        hands_only = np.nan_to_num(hands_only, nan=0.0).astype(np.float32)
                        if hands_only.shape[0] >= 5:
                            seq = normalize_sequence(hands_only, SEQUENCE_LENGTH)
                            seq = normalize_wrist(seq)
                            extracted_samples.append(seq)
                            
        # Augment up to MAX_SAMPLES
        augmented_samples = []
        if len(extracted_samples) > 0:
            while len(augmented_samples) < MAX_SAMPLES:
                for seq in extracted_samples:
                    augmented_samples.extend(augment_sequence(seq))
                    if len(augmented_samples) >= MAX_SAMPLES: break
                    
        for seq in augmented_samples[:MAX_SAMPLES]:
            X_data.append(seq.reshape(SEQUENCE_LENGTH, LANDMARK_DIM))
            y_data.append(LABEL_MAP[target_word])
        print(f"  -> Generated {len(augmented_samples[:MAX_SAMPLES])} samples for '{target_word}'")

    # --- 4. EXTRACT REAL WLASL SIGNS AS 'OTHER' ---
    print("\n[OTHER] Extracting real WLASL signs as negative samples...")
    other_glosses = ["hello", "book", "computer", "deaf", "help", "like", "no", "yes", "drink", "food"]
    extracted_other = []
    
    for i, item in enumerate(metadata):
        if item.get('gloss', '') in other_glosses:
            key = str(i)
            if key in landmarks_archive:
                lm = landmarks_archive[key]
                if lm is not None and len(lm.shape) == 3 and lm.shape[1] == 180:
                    hands_only = lm[:, 0:42, :]
                    hands_only = np.nan_to_num(hands_only, nan=0.0).astype(np.float32)
                    if hands_only.shape[0] >= 5:
                        seq = normalize_sequence(hands_only, SEQUENCE_LENGTH)
                        seq = normalize_wrist(seq)
                        extracted_other.append(seq)
                        
    # Augment 'other' class
    augmented_other = []
    if len(extracted_other) > 0:
        while len(augmented_other) < MAX_SAMPLES:
            for seq in extracted_other:
                augmented_other.extend(augment_sequence(seq))
                if len(augmented_other) >= MAX_SAMPLES: break
                
    for seq in augmented_other[:MAX_SAMPLES]:
        X_data.append(seq.reshape(SEQUENCE_LENGTH, LANDMARK_DIM))
        y_data.append(LABEL_MAP["other"])
    print(f"  -> Generated {len(augmented_other[:MAX_SAMPLES])} samples for 'other'")
    
else:
    print("\n[WARN] WLASL dataset not found! Please check paths.")

# --- 5. PREPARE DATA ---
X = np.array(X_data, dtype=np.float32)
y = np.array(y_data, dtype=np.int64)

print(f"\nTotal Dataset Size: {X.shape[0]} samples")
print(f"Input Shape: {X.shape[1:]}")

# Train/Test Split
indices = np.arange(X.shape[0])
np.random.shuffle(indices)
X = X[indices]
y = y[indices]

split = int(0.8 * len(X))
X_train, y_train = torch.tensor(X[:split]), torch.tensor(y[:split])
X_val, y_val = torch.tensor(X[split:]), torch.tensor(y[split:])

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=BATCH_SIZE)

# --- 6. PYTORCH LSTM MODEL ---
class ASLSequenceModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super(ASLSequenceModel, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.3)
        self.fc1 = nn.Linear(hidden_dim, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, num_classes)
        
    def forward(self, x):
        out, (hn, cn) = self.lstm(x)
        # Take the output of the last time step
        out = out[:, -1, :] 
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return out

model = ASLSequenceModel(input_dim=LANDMARK_DIM, hidden_dim=128, num_classes=len(CLASSES))
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("\nTraining PyTorch LSTM...")
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
    if (epoch+1) % 10 == 0:
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                outputs = model(batch_X)
                _, predicted = torch.max(outputs.data, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()
        val_acc = 100 * correct / total
        print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {total_loss/len(train_loader):.4f}, Val Acc: {val_acc:.2f}%")

torch.save(model.state_dict(), "custom_model.pt")
print(f"\nDone! PyTorch LSTM model saved to: custom_model.pt")
