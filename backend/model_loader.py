import os
import json
import numpy as np
import pickle

try:
    import ai_edge_litert.interpreter as tflite
    HAS_TFLITE = True
except ImportError:
    try:
        import tflite_runtime.interpreter as tflite
        HAS_TFLITE = True
    except ImportError:
        try:
            import tensorflow as tf
            HAS_TFLITE = True
        except ImportError:
            HAS_TFLITE = False

# Try MediaPipe Tasks API (0.10.x)
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    HAS_MEDIAPIPE_TASKS = True
except ImportError:
    HAS_MEDIAPIPE_TASKS = False

import torch
import torch.nn as nn

class ASLSequenceModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super(ASLSequenceModel, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.3)
        self.fc1 = nn.Linear(hidden_dim, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, num_classes)
        
    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :] 
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return out

class CustomSignModel:
    """Custom PyTorch LSTM model trained from WLASL and local videos to detect 'how_are_you', 'you', and 'want'."""
    SEQUENCE_LENGTH = 30
    CLASSES = ["other", "how_are_you", "want", "you"]

    def __init__(self, model_path="custom_model.pt"):
        self.model_path = os.path.join(os.path.dirname(__file__), model_path)
        self.model = None
        self.is_loaded = False
        self.load_model()

    def load_model(self):
        if not os.path.exists(self.model_path):
            print(f"[INFO] {self.model_path} not found. Skipping.")
            return
        try:
            self.model = ASLSequenceModel(input_dim=126, hidden_dim=128, num_classes=len(self.CLASSES))
            self.model.load_state_dict(torch.load(self.model_path, map_location=torch.device('cpu')))
            self.model.eval()
            self.is_loaded = True
            print("Custom PyTorch LSTM model loaded successfully!")
        except Exception as e:
            print(f"[ERROR] Failed to load PyTorch model: {e}")

    def predict_from_frames(self, bgr_frames):
        """
        Takes a list of 30 raw BGR numpy frames from the webcam,
        extracts hand landmarks, and predicts whether this is 'how_are_you'.
        Returns (label, confidence) tuple.
        """
        if not self.is_loaded or len(bgr_frames) < self.SEQUENCE_LENGTH:
            return None, 0.0
        try:
            all_lm = []
            for bgr in bgr_frames[-self.SEQUENCE_LENGTH:]:
                rgb = bgr[:, :, ::-1].copy()  # BGR -> RGB
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = self.landmarker.detect(mp_img)
                frame_lm = np.zeros((42, 3), dtype=np.float32)
                for i, hand_lms in enumerate(result.hand_landmarks):
                    if i >= 2:
                        break
                    handedness = result.handedness[i][0].category_name.lower()
                    offset = 0 if handedness == "left" else 21
                    for j, lm in enumerate(hand_lms):
                        frame_lm[offset + j] = [lm.x, lm.y, lm.z]
                all_lm.append(frame_lm)
            features = np.array(all_lm).flatten().reshape(1, -1)
            proba = self.clf.predict_proba(features)[0]
            classes = self.clf.classes_
            idx = np.argmax(proba)
            label = classes[idx]
            conf = float(proba[idx])
            return label, conf
        except Exception as e:
            print(f"[HowAreYou] Inference error: {e}")
            return None, 0.0

class KaggleASLModel:
    def __init__(self, model_path="model.tflite", index_map_path="sign_to_prediction_index_map.json"):
        self.model_path = os.path.join(os.path.dirname(__file__), model_path)
        self.index_map_path = os.path.join(os.path.dirname(__file__), index_map_path)
        self.interpreter = None
        self.prediction_map = {}
        self.is_loaded = False
        
        self.load_model()
        
    def load_model(self):
        if not HAS_TFLITE:
            print("[WARNING] TensorFlow/TFLite is not installed. Python 3.14 is currently not supported by TF.")
            return
            
        if not os.path.exists(self.model_path):
            print(f"[ERROR] Kaggle model not found at {self.model_path}")
            print("Please download a 250-word GISLR .tflite model from Kaggle and place it here.")
            return
            
        if os.path.exists(self.index_map_path):
            with open(self.index_map_path, 'r') as f:
                raw_map = json.load(f)
                # Reverse map: index -> word
                self.prediction_map = {v: k for k, v in raw_map.items()}
                
        try:
            if 'tflite' in globals():
                self.interpreter = tflite.Interpreter(model_path=self.model_path)
            else:
                self.interpreter = tf.lite.Interpreter(model_path=self.model_path)
            self.interpreter.allocate_tensors()
            self.is_loaded = True
            print("Kaggle 250-Word Pre-Trained Model Loaded Successfully!")
        except Exception as e:
            print(f"[ERROR] Failed to load Kaggle model: {e}")

    def predict(self, holistic_sequence):
        """
        Expects a numpy array of shape (N_frames, 543, 3) 
        where 543 is Face(468) + LHand(21) + Pose(33) + RHand(21)
        """
        if not self.is_loaded:
            return "Kaggle Model Missing (Check Terminal)"
            
        try:
            input_details = self.interpreter.get_input_details()
            output_details = self.interpreter.get_output_details()
            
            # Format input tensor to match Kaggle requirement
            # Some models expect [1, N, 543, 3] (4D) and some expect [N, 543, 3] (3D)
            input_tensor = np.array(holistic_sequence, dtype=np.float32)
            expected_dims = len(input_details[0]['shape'])
            
            if expected_dims == 4 and len(input_tensor.shape) == 3:
                input_tensor = np.expand_dims(input_tensor, axis=0)
            elif expected_dims == 3 and len(input_tensor.shape) == 4:
                input_tensor = np.squeeze(input_tensor, axis=0)
                
            # Pass tensor directly, preserving NaNs for missing hands
            pass
                
            # Check if we need to resize (cache the shape to prevent infinite reallocation memory leak)
            if not hasattr(self, '_current_input_shape') or self._current_input_shape != list(input_tensor.shape):
                self.interpreter.resize_tensor_input(input_details[0]['index'], input_tensor.shape)
                self.interpreter.allocate_tensors()
                self._current_input_shape = list(input_tensor.shape)
            
            self.interpreter.set_tensor(input_details[0]['index'], input_tensor)
            self.interpreter.invoke()
            
            output_data = self.interpreter.get_tensor(output_details[0]['index'])
            print(f"[DEBUG] Kaggle output shape: {output_data.shape}, dtype: {output_data.dtype}", flush=True)
            
            # Flatten to 1D if needed - handle various output shapes
            logits = output_data.flatten()
            
            # Apply softmax to convert raw logits to probabilities (0.0 to 1.0)
            e_x = np.exp(logits - np.max(logits))
            scores = e_x / e_x.sum(axis=0)
            
            predicted_index = int(np.argmax(scores))
            confidence = float(scores[predicted_index])
            
            word = self.prediction_map.get(predicted_index, f"Unknown Sign ({predicted_index})")
            return word, confidence
            
        except Exception as e:
            print(f"Inference Error: {e}", flush=True)
            import traceback
            traceback.print_exc()
            return "Inference Error", 0.0


# ==========================================
# WLASL ONNX MODEL (30 Conversational Words)
# ==========================================
try:
    import onnxruntime as ort
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False

class WLASLModel:
    """Secondary model trained on WLASL dataset for conversational words like 'how', 'you', etc."""
    
    SEQUENCE_LENGTH = 30
    # MuteMotion V1 landmark layout: 180 landmarks x 3 coords = 540
    # Order: 42 hand (L) + 42 hand (R) + 6 upper-body pose + 132 face = 180 landmarks
    NUM_LANDMARKS = 180
    
    def __init__(self, model_path="wlasl_model.onnx", labels_path="wlasl_labels.json"):
        self.model_path = os.path.join(os.path.dirname(__file__), model_path)
        self.labels_path = os.path.join(os.path.dirname(__file__), labels_path)
        self.session = None
        self.label_map = {}
        self.is_loaded = False
        
        self.load_model()
        
    def load_model(self):
        if not HAS_ONNX:
            print("[WARNING] onnxruntime not installed. WLASL model disabled.")
            return
            
        if not os.path.exists(self.model_path):
            print(f"[INFO] WLASL ONNX model not found at {self.model_path}. Skipping.")
            return
            
        if os.path.exists(self.labels_path):
            with open(self.labels_path, 'r') as f:
                self.label_map = json.load(f)  # {index_str: word}
                
        try:
            self.session = ort.InferenceSession(self.model_path)
            self.is_loaded = True
            print(f"WLASL 30-Word Conversational Model Loaded ({len(self.label_map)} classes)!")
        except Exception as e:
            print(f"[ERROR] Failed to load WLASL model: {e}")
    
    def _convert_holistic_to_wlasl(self, holistic_tensor):
        """
        Convert the frontend's 543-landmark holistic tensor to WLASL's 180-landmark format.
        
        Frontend sends (N, 543, 3):
            - Face: landmarks 0-467 (468 landmarks)
            - Left Hand: landmarks 468-488 (21 landmarks)
            - Pose: landmarks 489-521 (33 landmarks)
            - Right Hand: landmarks 522-542 (21 landmarks)
        
        WLASL MuteMotion V1 expects (N, 180, 3):
            - Left Hand: 21 landmarks (x, y, z) = 63 values
            - Right Hand: 21 landmarks (x, y, z) = 63 values  
            - Pose (upper body): 6 landmarks (x, y, z) = 18 values → nose(0), L/R shoulder(11,12), L/R elbow(13,14), L/R wrist(15,16) 
            - Face: subset of 132 face landmarks
        """
        n_frames = holistic_tensor.shape[0]
        
        # Extract components from the 543-landmark format
        face_all = holistic_tensor[:, 0:468, :]      # 468 face landmarks
        left_hand = holistic_tensor[:, 468:489, :]    # 21 left hand
        pose_all = holistic_tensor[:, 489:522, :]     # 33 pose landmarks
        right_hand = holistic_tensor[:, 522:543, :]   # 21 right hand
        
        # Select 6 upper-body pose landmarks: indices 0(nose), 11,12(shoulders), 13,14(elbows), 15,16(wrists)
        pose_upper_indices = [0, 11, 12, 13, 14, 15]
        pose_upper = pose_all[:, pose_upper_indices, :]  # (N, 6, 3)
        
        # Select 132 face landmarks (evenly spaced subset of 468)
        # MuteMotion uses a specific subset; we'll use evenly-spaced indices
        face_indices = np.linspace(0, 467, 132).astype(int)
        face_subset = face_all[:, face_indices, :]  # (N, 132, 3)
        
        # Concatenate in MuteMotion order: left_hand(21) + right_hand(21) + pose(6) + face(132) = 180
        wlasl_tensor = np.concatenate([left_hand, right_hand, pose_upper, face_subset], axis=1)
        
        return wlasl_tensor
    
    def predict(self, holistic_tensor):
        """
        Predict from a holistic tensor of shape (N_frames, 543, 3).
        Returns (word, confidence) tuple.
        """
        if not self.is_loaded:
            return None, 0.0
            
        try:
            # Convert 543-landmark format to 180-landmark WLASL format
            wlasl_tensor = self._convert_holistic_to_wlasl(holistic_tensor)
            
            # Normalize to fixed sequence length via temporal interpolation
            n_frames = wlasl_tensor.shape[0]
            if n_frames != self.SEQUENCE_LENGTH:
                indices = np.linspace(0, n_frames - 1, self.SEQUENCE_LENGTH).astype(int)
                wlasl_tensor = wlasl_tensor[indices]
            
            # Replace NaN with 0
            wlasl_tensor = np.nan_to_num(wlasl_tensor, nan=0.0).astype(np.float32)
            
            # Flatten: (30, 180, 3) -> (1, 30, 540)
            flat_input = wlasl_tensor.reshape(1, self.SEQUENCE_LENGTH, -1)
            
            # Run ONNX inference
            input_name = self.session.get_inputs()[0].name
            outputs = self.session.run(None, {input_name: flat_input})
            
            predictions = outputs[0][0]  # Shape: (num_classes,)
            predicted_idx = np.argmax(predictions)
            confidence = float(predictions[predicted_idx])
            
            word = self.label_map.get(str(predicted_idx), f"Unknown({predicted_idx})")
            
            return word, confidence
            
        except Exception as e:
            print(f"WLASL Inference Error: {e}")
            return None, 0.0
