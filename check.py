import cv2
import mediapipe as mp
import tkinter as tk
import numpy as np
from PIL import Image, ImageTk
import tensorflow as tf
from keras.models import load_model
# Mediapipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils
from tensorflow import keras
# Disable scientific notation for clarity
np.set_printoptions(suppress=True)

# Load the model
model = load_model("model/keras_Model.h5", compile=False)

# Load the labels
class_names = open("model/labels.txt", "r").readlines()

# Dummy prediction logic (replace with ML model)
def predict_sign(landmarks):
    pass
    

class SignApp:

    def __init__(self, root):

        self.root = root
        self.root.title("Sign Language Recognition")

        # Webcam label
        self.video_label = tk.Label(root)
        self.video_label.grid(row=0, column=0)

        # Text box for output
        tk.Label(root, text="Prediction", font=("Arial",18)).grid(row=0,column=1,pady=10)

        self.textbox = tk.Text(root, height=5, width=10, font=("Arial",28))
        self.textbox.grid(row=1, column=1, padx=20)

        self.cap = cv2.VideoCapture(0)

        self.update_frame()


    def update_frame(self):
        
        img_size=300
        IMG_SIZE=224

        ret, frame = self.cap.read()
        frame = cv2.flip(frame,1)
        h, w, c = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        predicted_class_name = "None"
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                x_list = []
                y_list = []
                for lm in hand_landmarks.landmark:
                    px = int(lm.x * w)
                    py = int(lm.y * h)
                    x_list.append(px)
                    y_list.append(py)
                x_min, x_max = min(x_list), max(x_list)
                y_min, y_max = min(y_list), max(y_list)

                # Add margin
                margin = 20
                x_min = max(0, x_min - margin)
                y_min = max(0, y_min - margin)
                x_max = min(w, x_max + margin)
                y_max = min(h, y_max + margin)
                img_white=np.ones((img_size,img_size,3),np.uint8)*255
                hand_crop = frame[y_min:y_max, x_min:x_max]
                handCropShape=hand_crop.shape
                h, w, _ = hand_crop.shape

                scale = 300 / max(h, w)
                new_w = int(w * scale)
                new_h = int(h * scale)
                resized_hand = cv2.resize(hand_crop, (new_w, new_h))
                x_offset = (300 - new_w) // 2
                y_offset = (300 - new_h) // 2
                
                img_white[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized_hand

                img = cv2.resize(img_white, (224, 224), interpolation=cv2.INTER_AREA)
                img = np.asarray(img, dtype=np.float32).reshape(1, 224, 224, 3)

                img = (img / 127.5) - 1
                prediction = model.predict(img)
                index = np.argmax(prediction)
                class_name = class_names[index]
                confidence_score = prediction[0][index]
                print("Class:", class_name[2:], end="")

                predicted_class_name=class_name[2:]





        # update textbox
        self.textbox.delete("1.0", tk.END)
        self.textbox.insert(tk.END, str(predicted_class_name))

        # convert frame for tkinter
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)

        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

        self.root.after(10, self.update_frame)


root = tk.Tk()
app = SignApp(root)
root.mainloop()