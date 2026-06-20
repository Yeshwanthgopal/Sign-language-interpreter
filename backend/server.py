import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import socketio
import numpy as np
import asyncio
from model_loader import KaggleASLModel, WLASLModel, CustomSignModel
import pickle
import time
import warnings
import threading
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()
sio = socketio.AsyncServer(async_mode='asgi', cors_allowed_origins='*', max_http_buffer_size=10000000) # 10MB limit
socket_app = socketio.ASGIApp(sio, app)

# ==========================================
# SURGICAL GRAMMAR AGENT (Hardcoded Rules)
# ==========================================
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

class LLMContextAgent:
    def __init__(self):
        self.buffer = {} # sid -> list of glosses
        self.noise_count = {} # sid -> int
        self.last_sign_time = {} # sid -> float
        self.is_generating = {} # sid -> bool
        
        print("\n>>> Loading Qwen-0.5B Local NLP Agent (0 API Calls) <<<")
        model_name = "Qwen/Qwen2.5-0.5B-Instruct"
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(model_name, device_map="cpu")
            print(">>> Local NLP Agent Loaded Successfully! <<<\n")
        except Exception as e:
            print(f">>> Failed to load Qwen: {e} <<<")
            self.model = None

    def add_word(self, sid, word):
        if word in ["Inference Error", "Kaggle Model Missing (Check Terminal)", "None", "TV", ""]:
            word = None # Treat noise as silence
            
        if sid not in self.buffer:
            self.buffer[sid] = []
            
        if word is not None:
            # Add to buffer if not a duplicate of the immediate last word
            if not self.buffer[sid] or self.buffer[sid][-1] != word:
                self.buffer[sid].append(word)
                print(f"[DEBUG] Buffer updated: {self.buffer[sid]}")
            self.noise_count[sid] = 0
            return False, []
            
        # If word is None (silence/resting), check if we should trigger LLM
        self.noise_count[sid] = self.noise_count.get(sid, 0) + 1
        
        # 6 consecutive noise batches = ~600ms of resting at effective max network framerate. 
        # Snappy response!
        if self.noise_count[sid] >= 6 and len(self.buffer[sid]) > 0 and not self.is_generating.get(sid):
            # Trigger generation!
            self.is_generating[sid] = True
            words_to_translate = list(self.buffer[sid])
            self.buffer[sid] = [] # Clear buffer
            return True, words_to_translate
                
        return False, []
        
    def generate_sentence(self, words):
        # Single word formatting bypass (fast path)
        if len(words) == 1:
            return words[0].capitalize() + "."
            
        if self.model is None:
            return " ".join(words).capitalize() + "."
            
        words_str = " ".join(words)
        messages = [
            {"role": "system", "content": "Translate the ASL signs to a minimal English sentence. Do NOT hallucinate extra words. ASL uses 'food' to mean 'eat' when acting as a verb. If the signs start with 'you want', format it as a question (e.g., 'Do you want...'). If the signs already form a natural English sentence, output them exactly as they are without changing any words.\n\nRespond ONLY with the translated English sentence. No introductory or concluding remarks.\n\nExamples:\nASL: you want food -> Do you want to eat?\nASL: you want food icecream -> Do you want to eat ice cream?\nASL: I hungry pizza -> I am hungry for pizza.\nASL: please food icecream -> Please eat ice cream.\nASL: I like food -> I like to eat.\nASL: hello how are you -> Hello, how are you?"},
            {"role": "user", "content": f"ASL: {words_str}"}
        ]
        
        try:
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
            
            outputs = self.model.generate(**inputs, max_new_tokens=30, do_sample=False)
            res = self.tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
            
            # Post-processing for stubborn small LLM behaviors
            if res.lower().startswith("you want"):
                res = "Do you want" + res[8:]
                if not res.endswith("?"):
                    res = res.rstrip(".") + "?"
                    
            return res
        except Exception as e:
            print(f"[NLP ERROR] {e}")
            return " ".join(words).capitalize() + "."

nlp_agent = LLMContextAgent()

# ==========================================
# 2. LOAD BOTH AI MODELS
# ==========================================
print("Loading Kaggle ASL Model (250 words)...")
try:
    kaggle_model = KaggleASLModel()
    print("Kaggle engine initialized.")
except Exception as e:
    print(f"Error loading Kaggle engine: {e}")
    kaggle_model = None

wlasl_model = None

# Custom unified multi-class PyTorch LSTM model
try:
    custom_model = CustomSignModel(model_path="custom_model.pt")
    print(f"Custom model: {'loaded' if custom_model.is_loaded else 'not found'}")
except Exception as e:
    custom_model = None

@app.get("/")
async def root():
    return {"message": "Local ASL Recognition Backend is running."}

# Dictionary to store Kaggle prediction history per client for temporal smoothing
client_kaggle_history = {}
client_custom_history = {}

def get_kaggle_smoothed(sid, raw_word, conf, threshold=0.35):
    """Temporal smoothing: require the same word 3 times in a row to emit if confidence is low."""
    if sid not in client_kaggle_history:
        client_kaggle_history[sid] = []
        
    history = client_kaggle_history[sid]
    history.append((raw_word, conf))
    
    # Keep last 3
    if len(history) > 3:
        history.pop(0)
        
    if len(history) < 3:
        return None, 0.0
        
    # Check if all 3 are the same word and all > threshold
    w1, c1 = history[0]
    w2, c2 = history[1]
    w3, c3 = history[2]
    
    if w1 == w2 == w3 == raw_word and c1 > threshold and c2 > threshold and c3 > threshold:
        # Clear history to avoid re-triggering immediately
        client_kaggle_history[sid] = []
        return raw_word, max(c1, c2, c3)
        
    # If confidence is exceptionally high (> 0.60), trigger immediately without history
    if conf > 0.60:
        client_kaggle_history[sid] = []
        return raw_word, conf
        
    return None, 0.0

@sio.on('connect')
async def connect(sid, environ):
    print(f"Client Connected: {sid}", flush=True)

@sio.on('disconnect')
async def disconnect(sid):
    print(f"Client Disconnected: {sid}", flush=True)

async def process_translation(sid, words):
    print(f"[DEBUG] LLM Triggered for words: {words}", flush=True)
    await sio.emit('prediction', {'text': f"Translating: {' '.join(words)}...", 'confidence': 1.0, 'is_final': False}, to=sid)
    
    # Run CPU-heavy LLM inference in threadpool so socket isn't blocked
    import asyncio
    sentence = await asyncio.to_thread(nlp_agent.generate_sentence, words)
    print(f"[DEBUG] LLM Output: {sentence}", flush=True)
    
    # Emit final sentence
    await sio.emit('prediction', {'text': sentence, 'confidence': 1.0, 'is_final': True}, to=sid)
    nlp_agent.is_generating[sid] = False

@sio.on('video_sequence')
async def handle_sequence(sid, sequence):
    """
    Receives a 30-frame sequence of Holistic Landmarks from the React frontend.
    sequence is a list of 30 frames.
    Each frame is a list of 543 landmarks (Face, LHand, Pose, RHand).
    """
    try:
        # Check if the sequence is valid
        if not sequence or len(sequence) == 0:
            print(f"[DEBUG] Empty sequence received from {sid}", flush=True)
            return
            
        n_frames = len(sequence)
        print(f"\n[DEBUG] === Received {n_frames} frames from {sid} ===", flush=True)
        
        # Initialize tensor with NaN
        tensor = np.full((n_frames, 543, 3), np.nan, dtype=np.float32)
        
        valid_frames = 0
        for i, frame in enumerate(sequence):
            if frame and len(frame) == 543:
                valid_frames += 1
                for j, lm in enumerate(frame):
                    if lm and len(lm) >= 3:
                        tensor[i, j, 0] = lm[0] if lm[0] is not None else np.nan
                        tensor[i, j, 1] = lm[1] if lm[1] is not None else np.nan
                        tensor[i, j, 2] = lm[2] if lm[2] is not None else np.nan
        
        # Debug: Check how many non-NaN values we have
        non_nan_count = np.count_nonzero(~np.isnan(tensor))
        total_values = tensor.size
        print(f"[DEBUG] Valid frames: {valid_frames}/{n_frames}, Non-NaN values: {non_nan_count}/{total_values}", flush=True)
        
        # Debug: Check hand landmarks specifically
        left_hand_data = tensor[:, 468:489, :]
        right_hand_data = tensor[:, 522:543, :]
        lh_valid = np.count_nonzero(~np.isnan(left_hand_data))
        rh_valid = np.count_nonzero(~np.isnan(right_hand_data))
        print(f"[DEBUG] Left hand non-NaN: {lh_valid}, Right hand non-NaN: {rh_valid}", flush=True)
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            
            # ========== MOTION THRESHOLD (RESTING DETECTION) ==========
            left_hand = tensor[:, 468:489, :2] 
            right_hand = tensor[:, 522:543, :2]
            pose_arms = tensor[:, [489+11, 489+12, 489+13, 489+14, 489+15, 489+16], :2]
            
            lh_movement = np.nanmax(left_hand, axis=0) - np.nanmin(left_hand, axis=0)
            rh_movement = np.nanmax(right_hand, axis=0) - np.nanmin(right_hand, axis=0)
            pose_movement = np.nanmax(pose_arms, axis=0) - np.nanmin(pose_arms, axis=0)
            
            max_movement = max(
                np.nanmax(lh_movement) if not np.all(np.isnan(lh_movement)) else 0,
                np.nanmax(rh_movement) if not np.all(np.isnan(rh_movement)) else 0,
                np.nanmax(pose_movement) if not np.all(np.isnan(pose_movement)) else 0
            )
            
            debug_info = f"LH:{lh_valid} RH:{rh_valid} Move:{max_movement:.3f}"
            await sio.emit('debug', {'info': debug_info}, to=sid)
            
            if max_movement < 0.02:
                print(f"[DEBUG] FILTERED: Resting", flush=True)
                # Pass None to advance silence timer
                trigger, words = nlp_agent.add_word(sid, None)
                if trigger:
                    asyncio.create_task(process_translation(sid, words))
                await sio.emit('prediction', {'text': '', 'confidence': 0.0}, to=sid)
                return
        
        # ========== MODEL INFERENCE ==========
        final_word = None
        final_conf = 0.0
        
        kaggle_word, kaggle_conf = "noise", 0.0
        if kaggle_model and kaggle_model.is_loaded:
            def run_kaggle():
                return kaggle_model.predict(tensor)
            kaggle_word, kaggle_conf = await asyncio.to_thread(run_kaggle)
            if kaggle_word in ["hello", "bye"]:
                if lh_valid > rh_valid:
                    kaggle_word = "bye"
                elif rh_valid > lh_valid:
                    kaggle_word = "hello"
            if kaggle_word in ["haveto", "closet", "arm", "vacuum", "jeans"]:
                kaggle_word = "noise"

        # Check Custom "How Are You?" and "You" models FIRST (HIGHEST priority)
        if final_word is None and (lh_valid > 0 or rh_valid > 0):
            hand_tensor = np.concatenate([
                tensor[:, 468:489, :],  # left hand
                tensor[:, 522:543, :],  # right hand
            ], axis=1)
            hand_clean = np.nan_to_num(hand_tensor, nan=0.0)
            
            # Normalize relative to wrist per frame for translation-invariance
            for t in range(hand_clean.shape[0]):
                if np.any(hand_clean[t, 0]):
                    hand_clean[t, :21] -= hand_clean[t, 0]
                if np.any(hand_clean[t, 21]):
                    hand_clean[t, 21:] -= hand_clean[t, 21]
                    
            features = hand_clean.flatten().reshape(1, -1)
            
            is_custom_transition = False
            
            # Check custom PyTorch LSTM model
            if custom_model and custom_model.is_loaded:
                import torch
                # Shape expected: (1, 30, 126)
                features = hand_clean.reshape(1, 30, -1)
                tensor_input = torch.tensor(features, dtype=torch.float32)
                
                def run_custom():
                    with torch.no_grad():
                        outputs = custom_model.model(tensor_input)
                        probs = torch.nn.functional.softmax(outputs, dim=1).numpy()[0]
                    return probs
                    
                probs = await asyncio.to_thread(run_custom)
                
                idx = np.argmax(probs)
                raw_label = custom_model.CLASSES[idx]
                raw_conf = float(probs[idx])
                
                print(f"[DEBUG] Custom Raw Check: '{raw_label}' ({raw_conf:.2f})", flush=True)
                
                # We already calculated lh_movement and rh_movement at the start of the function
                max_lh_move = np.nansum(lh_movement) if not np.all(np.isnan(lh_movement)) else 0
                max_rh_move = np.nansum(rh_movement) if not np.all(np.isnan(rh_movement)) else 0
                is_left_hand_active = max_lh_move > max_rh_move
                
                # Check hand presence
                lh_visible_frames = np.sum(np.any(hand_clean[:, :21, :] != 0, axis=(1,2)))
                rh_visible_frames = np.sum(np.any(hand_clean[:, 21:, :] != 0, axis=(1,2)))

                # Temporal Smoothing for Custom Model (prevents transition motion from triggering 'want')
                if sid not in client_custom_history:
                    client_custom_history[sid] = []
                history = client_custom_history[sid]
                history.append((raw_label, raw_conf))
                if len(history) > 3:
                    history.pop(0)
                
                label = "other"
                conf = 0.0
                
                # Karpathy Heuristics: Only trust Custom Model if there is actual motion!
                total_move = max_lh_move + max_rh_move
                is_actually_moving = total_move > 0.5  # Hand must move a substantial distance
                
                if len(history) == 3 and all(l == raw_label for l, c in history) and all(c >= 0.60 for l, c in history):
                    if not is_actually_moving:
                        print(f"[DEBUG] Custom Model VETOED: Hands are too still (Move: {total_move:.2f})")
                    else:
                        # Heuristics: "how_are_you" and "want" are two-handed signs
                        if raw_label in ["how_are_you", "want"]:
                            if lh_visible_frames > 10 and rh_visible_frames > 10:
                                label = raw_label
                                conf = raw_conf
                            else:
                                print(f"[DEBUG] Rejected '{raw_label}': Missing a hand (LH: {lh_visible_frames}/30, RH: {rh_visible_frames}/30)")
                        elif raw_label == "you":
                            label = raw_label
                            conf = raw_conf
                        else:
                            label = raw_label
                            conf = raw_conf

                if label != "other":
                    if label == "how_are_you":
                        final_word = "How are you?"
                        final_conf = conf
                    elif label == "want":
                        # Require both hands to move slightly for 'want'
                        if max_lh_move < 0.2 or max_rh_move < 0.2:
                            print(f"[DEBUG] 'want' rejected: One or both hands not moving enough.", flush=True)
                        else:
                            final_word = "want"
                            final_conf = conf
                    elif label == "you":
                        # User rule: Only trigger 'you' if the left hand is the active signing hand
                        if is_left_hand_active:
                            # VETO 'you' if Kaggle strongly thinks it's something else
                            if kaggle_conf >= 0.15 and kaggle_word not in ["noise", "you"]:
                                print(f"[DEBUG] YouModel VETOED by Kaggle '{kaggle_word}' ({kaggle_conf:.2f})", flush=True)
                            else:
                                final_word = "you"
                                final_conf = conf
                        else:
                            print(f"[DEBUG] 'you' rejected because left hand is not active.", flush=True)
                            
                    if final_word:
                        print(f"[DEBUG] Custom Triggered: '{final_word}' ({final_conf:.2f})", flush=True)
                elif label != "other" and conf > 0.20:
                    is_custom_transition = True

        # Kaggle model (250 words) - Only run if custom models didn't trigger
        if final_word is None and kaggle_model and kaggle_model.is_loaded:
            print(f"[DEBUG] Kaggle raw: '{kaggle_word}' ({kaggle_conf:.2f})", flush=True)
            
            # Send the raw debug info to overlay
            raw_debug = f"{debug_info} Raw:'{kaggle_word}' ({kaggle_conf:.2f})"
            await sio.emit('debug', {'info': raw_debug}, to=sid)
            
            # Temporal smoothing for Kaggle model
            smoothed_word, smoothed_conf = get_kaggle_smoothed(sid, kaggle_word, kaggle_conf, threshold=0.33)
            
            if smoothed_word and smoothed_word != "noise":
                if is_custom_transition:
                    print(f"[DEBUG] Kaggle suppressed because custom gesture is forming", flush=True)
                else:
                    final_word = smoothed_word
                    final_conf = smoothed_conf
        elif final_word is None:
            print(f"[DEBUG] Kaggle model not loaded! is_loaded={kaggle_model.is_loaded if kaggle_model else 'None'}", flush=True)
        
        # End Custom Models
        if final_word is None:
            print(f"[DEBUG] FILTERED: No confident prediction", flush=True)
            trigger, words = nlp_agent.add_word(sid, None)
            if trigger:
                asyncio.create_task(process_translation(sid, words))
            
            # ALWAYS emit a prediction event to unlock the frontend's `isProcessing` flag!
            if not nlp_agent.buffer.get(sid):
                await sio.emit('prediction', {'text': '', 'confidence': 0.0, 'is_final': False}, to=sid)
            else:
                current_buffer_text = " ".join(nlp_agent.buffer.get(sid, []))
                await sio.emit('prediction', {'text': f"Recognized: {current_buffer_text}...", 'confidence': 1.0, 'is_final': False}, to=sid)
            return
            
        if final_word and final_word != "noise":
            print(f"[DEBUG] >>> EMITTING WORD: '{final_word}' <<<", flush=True)
            trigger, sentence = nlp_agent.add_word(sid, final_word)
            
            # Emit the current buffer to show immediate feedback!
            current_buffer_text = " ".join(nlp_agent.buffer.get(sid, []))
            if current_buffer_text:
                await sio.emit('prediction', {'text': f"Recognized: {current_buffer_text}...", 'confidence': 1.0, 'is_final': False}, to=sid)
                
            if trigger:
                asyncio.create_task(process_translation(sid, sentence))
        
    except Exception as e:
        print(f"[ERROR] Processing error: {e}", flush=True)
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("Starting Fast Local Backend...", flush=True)
    uvicorn.run("server:socket_app", host="127.0.0.1", port=8000, reload=True)
