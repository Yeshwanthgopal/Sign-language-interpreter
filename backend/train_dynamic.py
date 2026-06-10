import numpy as np
from sklearn.ensemble import RandomForestClassifier
import pickle
import os

SEQ_LEN = 30

def create_base_pose(pose_type):
    # MediaPipe returns 21 landmarks, each with x,y,z
    pose = np.zeros((21, 3))
    
    # Default folded fingers
    for i in range(1, 21):
        pose[i] = [0.0, -0.1, 0.0] 
    
    if pose_type in ["Hello", "Thank You"]:
        pose[4] = [-0.2, -0.6, 0] 
        pose[8] = [-0.1, -1.0, 0] 
        pose[12] = [0.0, -1.0, 0] 
        pose[16] = [0.1, -1.0, 0] 
        pose[20] = [0.2, -0.9, 0] 
        
    elif pose_type == "Sorry":
        for i in [8, 12, 16, 20]: pose[i] = [0.0, -0.2, 0] 
        pose[4] = [-0.5, -0.5, 0] 
        
    elif pose_type == "Yes":
        for i in [8, 12, 16, 20]: pose[i] = [0.0, -0.2, 0] 
        pose[4] = [-0.2, -0.2, 0] 
        
    elif pose_type == "No_Start": # Open before pinch
        pose[4] = [-0.2, -0.6, 0] 
        pose[8] = [-0.2, -1.0, 0] 
        pose[12] = [-0.2, -1.0, 0] 
        pose[16] = [0.1, -0.2, 0] 
        pose[20] = [0.2, -0.2, 0] 

    elif pose_type == "No_End": # Pinched
        pose[4] = [-0.2, -0.6, 0] 
        pose[8] = [-0.2, -0.6, 0] 
        pose[12] = [-0.2, -0.6, 0] 
        pose[16] = [0.1, -0.2, 0] 
        pose[20] = [0.2, -0.2, 0] 
        
    return pose

def generate_sequence(label):
    seq = np.zeros((SEQ_LEN, 21, 3))
    
    if label == "Yes":
        base = create_base_pose("Yes")
        for t in range(SEQ_LEN):
            # Nodding motion: Y coordinate moves up and down
            offset_y = 0.2 * np.sin(t * np.pi / 15)
            seq[t] = base + np.array([0, offset_y, 0])
            
    elif label == "No":
        start_pose = create_base_pose("No_Start")
        end_pose = create_base_pose("No_End")
        for t in range(SEQ_LEN):
            # Interpolate from start to end over 15 frames, then hold
            progress = min(1.0, t / 15.0)
            seq[t] = start_pose * (1 - progress) + end_pose * progress
            
    elif label == "Hello":
        base = create_base_pose("Hello")
        for t in range(SEQ_LEN):
            # Waving motion: X coordinate moves left and right
            offset_x = 0.3 * np.sin(t * np.pi / 10)
            seq[t] = base + np.array([offset_x, 0, 0])
            
    elif label == "Thank You":
        base = create_base_pose("Thank You")
        for t in range(SEQ_LEN):
            # Hand moves forward (Z) and down (Y)
            progress = t / 30.0
            seq[t] = base + np.array([0, 0.5 * progress, -0.5 * progress])
            
    elif label == "Sorry":
        base = create_base_pose("Sorry")
        for t in range(SEQ_LEN):
            # Circular rubbing motion
            offset_x = 0.2 * np.cos(t * np.pi / 15)
            offset_y = 0.2 * np.sin(t * np.pi / 15)
            seq[t] = base + np.array([offset_x, offset_y, 0])
            
    return seq.flatten()

def generate_dynamic_dataset(samples_per_class=1000):
    classes = ["Hello", "Sorry", "Yes", "No", "Thank You"]
    X = []
    y = []
    
    for label in classes:
        for _ in range(samples_per_class):
            base_seq = generate_sequence(label).reshape(SEQ_LEN, 21, 3)
            # Normalize entire sequence relative to the wrist in Frame 0 to preserve motion path!
            start_wrist = base_seq[0, 0].copy()
            for t in range(SEQ_LEN):
                base_seq[t] -= start_wrist
                
            # Add noise to every coordinate in the sequence
            noise = np.random.normal(0, 0.03, base_seq.size)
            sample = base_seq.flatten() + noise
            X.append(sample)
            y.append(label)
            
    return np.array(X), np.array(y)

if __name__ == "__main__":
    print("Generating Dynamic Time-Series Dataset (30 frames per sample)...")
    X, y = generate_dynamic_dataset()
    print(f"Generated {len(X)} training sequences.")
    
    print("Training Sequence Random Forest Classifier...")
    clf = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42)
    clf.fit(X, y)
    
    accuracy = clf.score(X, y)
    print(f"Training Complete! Dynamic Model Accuracy: {accuracy * 100:.2f}%")
    
    model_path = os.path.join(os.path.dirname(__file__), "dynamic_asl_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(clf, f)
        
    print(f"Dynamic Sequence Model saved to {model_path}!")
