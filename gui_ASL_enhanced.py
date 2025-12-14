import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import tensorflow as tf
import mediapipe as mp
from collections import deque
import pandas as pd
import time

# ------------------------------
# Configuration & Constants
# ------------------------------
MODEL_PATH = r"D:\3rd first term\Computer vision\ASL-rf-tf-fr\asl_joint_relations_model.h5"
CLASSES_CSV = r"D:\3rd first term\Computer vision\ASL data\ASL.v2i.multiclassrgb\_classes_train.csv"
WEBCAM_ID = 0
SMOOTHING_WINDOW = 5
PROB_THRESHOLD = 0.5

# Colors
COLOR_BG = "#2c3e50"
COLOR_PANEL = "#34495e"
COLOR_TEXT = "#ecf0f1"
COLOR_ACCENT_GREEN = "#27ae60"
COLOR_ACCENT_RED = "#e74c3c"
COLOR_ACCENT_BLUE = "#3498db"
COLOR_BTN_TEXT = "#ffffff"

class HoverButton(tk.Button):
    def __init__(self, master, **kw):
        self.default_bg = kw.get("bg", COLOR_PANEL)
        self.hover_bg = kw.pop("hover_bg", self.default_bg)
        super().__init__(master, **kw)
        self.bind("<Enter>", self.on_enter)
        self.bind("<Leave>", self.on_leave)

    def on_enter(self, e):
        self['bg'] = self.hover_bg

    def on_leave(self, e):
        self['bg'] = self.default_bg

class ASLApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ASL Recognition System - Enhanced")
        self.root.geometry("1200x750")
        self.root.configure(bg=COLOR_BG)

        # Initialize resources
        self.load_resources()
        
        # Setup GUI
        self.setup_ui()
        
        # Start Camera
        self.cap = cv2.VideoCapture(WEBCAM_ID)
        self.running = True
        self.update_camera()

    def load_resources(self):
        """Load model, classes, and MediaPipe."""
        print("Loading resources...")
        
        # Load Classes
        try:
            df_header = pd.read_csv(CLASSES_CSV, nrows=0)
            self.class_names = list(df_header.columns[1:])
            self.num_classes = len(self.class_names)
            print(f"Loaded {self.num_classes} classes.")
        except Exception as e:
            print(f"Error loading classes: {e}")
            self.class_names = []

        # Load Model
        try:
            self.model = tf.keras.models.load_model(MODEL_PATH)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None

        # MediaPipe
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Smoothing Queue
        self.prob_queue = deque(maxlen=SMOOTHING_WINDOW)
        
        # State
        self.written_word = ""
        self.current_prediction = ""
        self.prev_time = time.time()
        self.pulse_state = 0

    def setup_ui(self):
        """Create the modern GUI layout."""
        # Style configuration
        style = ttk.Style()
        style.theme_use('clam')
        style.configure("TFrame", background=COLOR_BG)
        style.configure("TLabelframe", background=COLOR_BG, foreground=COLOR_TEXT)
        style.configure("TLabelframe.Label", background=COLOR_BG, foreground=COLOR_TEXT, font=("Segoe UI", 12, "bold"))
        style.configure("TLabel", background=COLOR_BG, foreground=COLOR_TEXT)

        # Main Container
        main_container = ttk.Frame(self.root, padding="20")
        main_container.pack(fill=tk.BOTH, expand=True)

        # Left Panel: Camera
        left_panel = ttk.LabelFrame(main_container, text=" Live Feed ", padding="10")
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 20))
        
        self.camera_label = ttk.Label(left_panel)
        self.camera_label.pack(fill=tk.BOTH, expand=True)

        # Right Panel: Controls & Output
        right_panel = ttk.Frame(main_container)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=0)

        # 1. Prediction Display
        pred_frame = ttk.LabelFrame(right_panel, text=" Current Sign ", padding="20")
        pred_frame.pack(fill=tk.X, pady=(0, 20))
        
        self.pred_var = tk.StringVar(value="...")
        self.pred_label = tk.Label(
            pred_frame, textvariable=self.pred_var,
            font=("Segoe UI", 72, "bold"), fg=COLOR_TEXT, bg=COLOR_BG
        )
        self.pred_label.pack()

        # 2. Sentence Display
        sent_frame = ttk.LabelFrame(right_panel, text=" Constructed Sentence ", padding="10")
        sent_frame.pack(fill=tk.X, pady=10)
        
        self.word_label = tk.Label(
            sent_frame, text="", font=("Consolas", 24), 
            fg=COLOR_BG, bg=COLOR_TEXT, relief="flat", height=2, width=20, anchor="w", padx=10
        )
        self.word_label.pack(fill=tk.X)

        # 3. Controls
        ctrl_frame = ttk.LabelFrame(right_panel, text=" Controls ", padding="15")
        ctrl_frame.pack(fill=tk.X, pady=20)

        # Custom Hover Buttons
        self.btn_add = HoverButton(
            ctrl_frame, text="Add Letter [Enter]", command=self.add_letter,
            bg=COLOR_ACCENT_GREEN, fg=COLOR_BTN_TEXT, hover_bg="#2ecc71",
            font=("Segoe UI", 11, "bold"), relief="flat", pady=8
        )
        self.btn_add.pack(fill=tk.X, pady=5)
        
        self.btn_space = HoverButton(
            ctrl_frame, text="Add Space [Space]", command=self.add_space,
            bg=COLOR_ACCENT_BLUE, fg=COLOR_BTN_TEXT, hover_bg="#5dade2",
            font=("Segoe UI", 11, "bold"), relief="flat", pady=8
        )
        self.btn_space.pack(fill=tk.X, pady=5)
        
        self.btn_del = HoverButton(
            ctrl_frame, text="Delete Last [Back]", command=self.del_letter,
            bg=COLOR_ACCENT_RED, fg=COLOR_BTN_TEXT, hover_bg="#e74c3c",
            font=("Segoe UI", 11, "bold"), relief="flat", pady=8
        )
        self.btn_del.pack(fill=tk.X, pady=5)
        
        self.btn_clear = HoverButton(
            ctrl_frame, text="Clear All", command=self.clear_all,
            bg=COLOR_PANEL, fg=COLOR_TEXT, hover_bg="#7f8c8d",
            font=("Segoe UI", 11), relief="flat", pady=8
        )
        self.btn_clear.pack(fill=tk.X, pady=5)

        # 4. Info / FPS
        self.fps_var = tk.StringVar(value="FPS: 0.0")
        ttk.Label(right_panel, textvariable=self.fps_var, font=("Consolas", 10)).pack(side=tk.BOTTOM, anchor="e")

        # Keyboard Bindings
        self.root.bind('<Return>', lambda e: self.animate_click(self.btn_add, self.add_letter))
        self.root.bind('<space>', lambda e: self.animate_click(self.btn_space, self.add_space))
        self.root.bind('<BackSpace>', lambda e: self.animate_click(self.btn_del, self.del_letter))

    def animate_click(self, button, command):
        """Visual feedback for keyboard shortcuts."""
        original_bg = button['bg']
        button['bg'] = "#ffffff" # Flash white
        button['fg'] = COLOR_BG
        self.root.after(100, lambda: self.reset_btn(button, original_bg))
        command()

    def reset_btn(self, button, color):
        button['bg'] = color
        button['fg'] = COLOR_BTN_TEXT

    def normalize_joints(self, joints):
        joints = np.array(joints).reshape(21, 3).astype(np.float32)
        wrist = joints[0].copy()
        joints = joints - wrist
        max_val = np.max(np.linalg.norm(joints, axis=1))
        if max_val > 0:
            joints = joints / max_val
        return joints.flatten()

    def extract_hand_joints(self, frame):
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(img_rgb)
        if not results.multi_hand_landmarks:
            return None, None
        hand = results.multi_hand_landmarks[0]
        joints = []
        for lm in hand.landmark:
            joints.extend([lm.x, lm.y, lm.z])
        return np.array(joints, dtype=np.float32), hand

    def update_camera(self):
        if not self.running:
            return

        ret, frame = self.cap.read()
        if ret:
            # Mirror frame
            frame = cv2.flip(frame, 1)
            display_frame = frame.copy()

            # Detection
            joints, hand_lm = self.extract_hand_joints(frame)

            if joints is not None and self.model:
                norm = self.normalize_joints(joints)
                input_data = np.expand_dims(norm, 0)
                
                # Predict
                preds = self.model.predict(input_data, verbose=0)[0]
                self.prob_queue.append(preds)
                
                # Smooth
                avg_probs = np.mean(self.prob_queue, axis=0)
                best_idx = np.argmax(avg_probs)
                prob = avg_probs[best_idx]

                if prob > PROB_THRESHOLD:
                    self.current_prediction = self.class_names[best_idx]
                    self.pred_var.set(self.current_prediction)
                    
                    # Pulse Effect
                    self.pulse_state = (self.pulse_state + 1) % 20
                    if self.pulse_state < 10:
                        self.pred_label.config(fg=COLOR_ACCENT_GREEN)
                    else:
                        self.pred_label.config(fg="#2ecc71") # Slightly lighter green
                else:
                    self.current_prediction = ""
                    self.pred_var.set("...")
                    self.pred_label.config(fg=COLOR_TEXT)

                # Draw Landmarks
                self.mp_drawing.draw_landmarks(display_frame, hand_lm, self.mp_hands.HAND_CONNECTIONS)
            else:
                self.current_prediction = ""
                self.pred_var.set("...")
                self.pred_label.config(fg=COLOR_TEXT)

            # Calculate FPS
            curr_time = time.time()
            fps = 1 / (curr_time - self.prev_time) if curr_time > self.prev_time else 0
            self.prev_time = curr_time
            self.fps_var.set(f"FPS: {fps:.1f}")

            # Convert to Tkinter Image
            img = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)
            imgtk = ImageTk.PhotoImage(image=img)
            
            self.camera_label.imgtk = imgtk
            self.camera_label.configure(image=imgtk)

        self.root.after(10, self.update_camera)

    def add_letter(self):
        if self.current_prediction:
            self.written_word += self.current_prediction
            self.update_word_display()

    def add_space(self):
        self.written_word += " "
        self.update_word_display()

    def del_letter(self):
        self.written_word = self.written_word[:-1]
        self.update_word_display()
        
    def clear_all(self):
        self.written_word = ""
        self.update_word_display()

    def update_word_display(self):
        self.word_label.config(text=self.written_word)

    def on_close(self):
        self.running = False
        if self.cap.isOpened():
            self.cap.release()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = ASLApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
