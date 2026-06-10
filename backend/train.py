import numpy as np
from sklearn.ensemble import RandomForestClassifier
import pickle
import os

def create_base_pose(pose_type):
    # MediaPipe returns 21 landmarks, each with x,y,z (63 features total)
    pose = np.zeros((21, 3))
    
    # Base configuration: wrist at (0,0,0)
    # Default state for all fingers is "folded" (close to the wrist)
    for i in range(1, 21):
        pose[i] = [0.0, -0.1, 0.0] 
    
    # True ASL: "Hello" (Flat B-handshape, fingers together, thumb alongside)
    if pose_type == "Hello":
        pose[4] = [-0.2, -0.6, 0] # Thumb slightly tucked
        pose[8] = [-0.1, -1.0, 0] # Index Tip
        pose[12] = [0.0, -1.0, 0] # Middle Tip
        pose[16] = [0.1, -1.0, 0] # Ring Tip
        pose[20] = [0.2, -0.9, 0] # Pinky Tip
        
    # True ASL: "Sorry" (A-handshape, fist with thumb sticking out to the side)
    elif pose_type == "Sorry":
        for i in [8, 12, 16, 20]: pose[i] = [0.0, -0.2, 0] # Fingers tightly folded
        pose[4] = [-0.5, -0.5, 0] # Thumb resting alongside
        
    # True ASL: "Yes" (S-handshape, fist with thumb wrapped across front of fingers)
    elif pose_type == "Yes":
        for i in [8, 12, 16, 20]: pose[i] = [0.0, -0.2, 0] # Fingers tightly folded
        pose[4] = [-0.2, -0.2, 0] # Thumb wrapped across
        
    # True ASL: "No" (Index and Middle fingers snap down to touch the thumb tip)
    elif pose_type == "No":
        pose[4] = [-0.2, -0.6, 0] # Thumb tip up
        pose[8] = [-0.2, -0.6, 0] # Index pinched to thumb
        pose[12] = [-0.2, -0.6, 0] # Middle pinched to thumb
        pose[16] = [0.1, -0.2, 0] # Ring folded
        pose[20] = [0.2, -0.2, 0] # Pinky folded
        
    # True ASL: "I Love You" (ILY handshape, universal sign)
    elif pose_type == "I Love You":
        pose[4] = [-0.5, -0.5, 0] # Thumb out
        pose[8] = [-0.2, -1.0, 0] # Index up
        pose[12] = [0.0, -0.2, 0] # Middle folded
        pose[16] = [0.1, -0.2, 0] # Ring folded
        pose[20] = [0.5, -0.8, 0] # Pinky up
        
    return pose.flatten()

def generate_dataset(samples_per_class=2000):
    classes = ["Hello", "Sorry", "Yes", "No", "I Love You"]
    X = []
    y = []
    
    for label in classes:
        base_pose = create_base_pose(label)
        for _ in range(samples_per_class):
            # Add random gaussian noise to simulate human variance, different hand sizes, and messy signing
            noise = np.random.normal(0, 0.08, 63)
            sample = base_pose + noise
            X.append(sample)
            y.append(label)
            
    return np.array(X), np.array(y)

if __name__ == "__main__":
    print("Initializing Autonomous AI Training Pipeline...")
    print("Generating synthetic ASL MediaPipe dataset for universal words...")
    X, y = generate_dataset()
    print(f"Generated {len(X)} training samples with simulated human variance.")
    
    print("Training Scikit-Learn Random Forest Classifier...")
    clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    clf.fit(X, y)
    
    accuracy = clf.score(X, y)
    print(f"Training Complete! Model Accuracy on Synthetic Data: {accuracy * 100:.2f}%")
    
    # Save the model
    model_path = os.path.join(os.path.dirname(__file__), "asl_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(clf, f)
        
    print(f"Model successfully saved to {model_path}!")
    print("The backend 'Brain' is now ready for real-time offline inference.")
