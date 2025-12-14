# Real-Time American Sign Language (ASL) Recognition System

## 📌 Project Overview
This project is a **Real-Time ASL Alphabet Recognition System** that uses computer vision and deep learning to translate hand signs into text. It leverages **MediaPipe** for robust hand tracking and a custom-trained **TensorFlow/Keras** model for classification.

The system includes:
- **Real-time Inference**: Detects and classifies signs via webcam.
- **GUI Application**: A user-friendly interface to build words and sentences.
- **Robust Preprocessing**: Normalization techniques to handle different hand sizes and positions.

---

## 🛠️ System Architecture

The pipeline consists of four main stages:

1.  **Input**: Video stream from the webcam.
2.  **Feature Extraction**: **MediaPipe Hands** detects 21 3D landmarks (joints) of the hand.
3.  **Preprocessing**: 
    - **Relative Positioning**: Converts absolute coordinates to relative coordinates (wrist as origin).
    - **Normalization**: Scales the hand to a unit size to be invariant to camera distance.
4.  **Classification**: A Neural Network predicts the probability of each ASL letter.
5.  **Smoothing**: A rolling average of predictions stabilizes the output and reduces flickering.

---

## 💻 Key Code Snippets

### 1. Feature Extraction (MediaPipe)
We use MediaPipe to extract 21 landmarks (x, y, z) for each hand.

```python
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)

def extract_hand_joints(frame):
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        joints = []
        for lm in hand.landmark:
            joints.extend([lm.x, lm.y, lm.z]) # Flatten to 63 features
        return np.array(joints), hand
    return None, None
```

### 2. Data Normalization (Crucial)
To ensure the model works regardless of where the hand is in the frame or how close it is to the camera, we normalize the coordinates.

```python
def normalize_joints(joints):
    # Reshape to (21, 3)
    joints = np.array(joints).reshape(21, 3)
    
    # 1. Center around wrist (first landmark)
    wrist = joints[0].copy()
    joints = joints - wrist
    
    # 2. Scale by maximum distance to be size-invariant
    max_val = np.max(np.linalg.norm(joints, axis=1))
    if max_val > 0:
        joints = joints / max_val
        
    return joints.flatten()
```

### 3. Prediction & Smoothing
We use a queue to average predictions over the last few frames (e.g., 5 frames) to prevent the label from jittering.

```python
from collections import deque

# Queue to store last 5 predictions
prob_queue = deque(maxlen=5)

# ... inside loop ...
probs = model.predict(input_data)[0]
prob_queue.append(probs)

# Average probabilities
avg_probs = np.mean(prob_queue, axis=0)
prediction = class_names[np.argmax(avg_probs)]
```

---

## 🚀 Installation & Usage

### Requirements
Ensure you have the following libraries installed:
```bash
pip install opencv-python numpy pandas mediapipe tensorflow pillow
```

### Running the System
1.  **Real-time Testing**:
    Run the testing script to see the raw detection and probabilities.
    ```bash
    python testing.py
    ```

2.  **GUI Application**:
    Run the GUI to type words using sign language.
    ```bash
    python gui_ASL.py
    ```

---

## 📂 File Structure
- `testing.py`: Core script for real-time inference and visualization.
- `gui_ASL.py`: Tkinter-based application for user interaction.
- `asl_joint_relations_model.h5`: The trained Deep Learning model.
- `asl-rf-tf-fr.ipynb`: Notebook used for data analysis and model training.
