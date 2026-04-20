import numpy as np
import cv2
from PIL import Image,ImageTk
from keras.models import load_model
import datetime
import os
import mediapipe as mp
import tensorflow as tf
from tensorflow import keras
# Disable scientific notation for clarity
np.set_printoptions(suppress=True)

# Load the model
model = load_model("model/keras_Model.h5", compile=False)

# Load the labels
class_names = open("model/labels.txt", "r").readlines()
#model=tf.keras.models.load_model("vgg16_opencv_signs.keras")

#class_names = sorted(os.listdir("data"))

#print("Classes:", class_names)

IMG_SIZE=224

mode=False
maxHands=2
detection=0.5
confidence=0.2

MAX_SAMPLES=200
SAMPLE_COUNT=0
CURRENT_LABEL=None
mpHands=mp.solutions.hands
hands=mpHands.Hands()
mdraw=mp.solutions.drawing_utils

draw=True

#img_count=0
#folder=input("Enter Folder Name")
#folder_path="data/"+folder
#os.makedirs(folder_path, exist_ok=True)
#saving=False
data=[]
cap = cv2.VideoCapture(0)
img_size=300
while True:
    ret,image=cap.read()
    h, w, c = image.shape
    imgRGB=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    results=hands.process(imgRGB)
    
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
            hand_crop = image[y_min:y_max, x_min:x_max]
            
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

            cv2.putText(image,str(class_name[2:]),(100,50),cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,255),2)
            #cv2.putText(image,str(np.round(confidence_score * 100))[:-2]+"%",(100,50),cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,255),2)

            if hand_crop.size != 0:
                pass
                #cv2.imshow("Hand Only", hand_crop)
                #cv2.imshow("Image white", img_white)   
            if draw:
                mdraw.draw_landmarks(image,hand_landmarks,mpHands.HAND_CONNECTIONS)
        
    cv2.imshow("image",image)
    key = cv2.waitKey(1) & 0xff
    if key ==ord('q'):
        break
cap.release()
cv2.destroyAllWindows()