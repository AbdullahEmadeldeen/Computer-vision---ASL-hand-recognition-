import cv2
import time
import numpy as np
import pandas as pd
import mediapipe as mp
import tensorflow as tf
from collections import deque



MODEL_PATH = r"D:\3rd first term\Computer vision\ASL-rf-tf-fr\asl_joint_relations_model.h5"  
CLASSES_CSV = r"D:\3rd first term\Computer vision\ASL data\ASL.v2i.multiclassrgb\_classes_train.csv"   
WEBCAM_ID = 0
PROB_THRESHOLD = 0.4      # show labels with prob >= this (for multi-label)
TOP_K = 3                 # or show top k predictions if none over threshold
SMOOTHING_WINDOW = 5      # average predictions over last N frames (set 1 to disable)

df_header = pd.read_csv(CLASSES_CSV, nrows=0)
class_names = list(df_header.columns[1:])  
num_classes = len(class_names)
print(f"Loaded {num_classes} classes.")

model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded:", MODEL_PATH)

# Mediapipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# smoothing queue for probabilities
prob_queue = deque(maxlen=SMOOTHING_WINDOW)

# normalization function same as training
def normalize_joints(joints):
    """
    joints: flat array length 63 (21 x 3)
    returns normalized flattened joints
    """
    joints = np.array(joints).reshape(21, 3).astype(np.float32)
    wrist = joints[0].copy()
    joints = joints - wrist  # translate so wrist is origin
    max_val = np.max(np.linalg.norm(joints, axis=1))
    if max_val > 0:
        joints = joints / max_val
    return joints.flatten()

def extract_hand_joints_from_bgr(frame):
    """Return (flattened 63-dim vector, hand_landmarks) or (None, None) if no hand detected"""
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    if not results.multi_hand_landmarks:
        return None, None
    hand = results.multi_hand_landmarks[0]
    joints = []
    for lm in hand.landmark:
        joints.extend([lm.x, lm.y, lm.z])
    return np.array(joints, dtype=np.float32), hand

# Video capture
cap = cv2.VideoCapture(WEBCAM_ID)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam (index {}).".format(WEBCAM_ID))

prev_time = time.time()
frame_count = 0

print("Starting realtime ASL... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break

    # mirror for natural behaviour
    frame = cv2.flip(frame, 1)
    display_frame = frame.copy()

    joints, hand_landmarks = extract_hand_joints_from_bgr(frame)
    if joints is not None:
        norm_joints = normalize_joints(joints)
        x_input = np.expand_dims(norm_joints, axis=0)  # shape (1,63)

        # predict
        probs = model.predict(x_input, verbose=0)[0]  # (num_classes,)
        prob_queue.append(probs)

        # smoothing: average over queue
        avg_probs = np.mean(np.stack(prob_queue, axis=0), axis=0)
        # select labels to show
        labels_idx = np.where(avg_probs >= PROB_THRESHOLD)[0]
        if labels_idx.size == 0:
            # fallback to top-k
            labels_idx = np.argsort(avg_probs)[-TOP_K:][::-1]
        else:
            # sort selected by probability desc
            labels_idx = labels_idx[np.argsort(avg_probs[labels_idx])[::-1]]

        # draw landmarks
        mp_drawing.draw_landmarks(display_frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # show predictions on frame
        y0 = 30
        for i, idx in enumerate(labels_idx):
            text = f"{class_names[idx]}: {avg_probs[idx]:.2f}"
            cv2.putText(display_frame, text, (10, y0 + i*25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2, cv2.LINE_AA)
    else:
        # no hand detected: clear queue (or keep it if you prefer persistent smoothing)
        prob_queue.append(np.zeros(num_classes, dtype=np.float32))
        cv2.putText(display_frame, "No hand detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2, cv2.LINE_AA)

    # compute and show FPS
    frame_count += 1
    if frame_count >= 5:
        cur_time = time.time()
        fps = frame_count / (cur_time - prev_time)
        prev_time = cur_time
        frame_count = 0
    else:
        fps = 0.0
    cv2.putText(display_frame, f"FPS: {fps:.1f}", (10, display_frame.shape[0]-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2, cv2.LINE_AA)

    cv2.imshow("ASL Real-time (press q to quit)", display_frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

# cleanup
cap.release()
cv2.destroyAllWindows()
hands.close()
print("Exited.")
