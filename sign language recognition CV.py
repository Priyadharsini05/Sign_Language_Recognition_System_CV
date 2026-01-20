#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import cv2
import numpy as np
from tensorflow.keras.utils import Sequence
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import TimeDistributed, LSTM, Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model, Sequential
from sklearn.model_selection import train_test_split

DATASET_PATH = r"C:\Users\priya\Downloads\Processed_Frames"
BATCH_SIZE = 2
FRAME_COUNT = 20
IMG_SIZE = (112, 112)

classes = os.listdir(DATASET_PATH)
label_dict = {cls: i for i, cls in enumerate(classes)}

# ---------------- Generator ----------------
class VideoFrameGenerator(Sequence):
    def __init__(self, dataset_path, classes, batch_size=2, frame_count=20, img_size=(112,112)):
        self.dataset_path = dataset_path
        self.classes = classes
        self.batch_size = batch_size
        self.frame_count = frame_count
        self.img_size = img_size
        self.videos = []
        self.labels = []

        for i, cls in enumerate(classes):
            files = os.listdir(os.path.join(dataset_path, cls))
            videos_dict = {}
            for f in files:
                vid_id = f.split('_frame')[0]
                videos_dict.setdefault(vid_id, []).append(f)
            for vid_id, frames in videos_dict.items():
                if len(frames) >= frame_count:
                    self.videos.append([cls, vid_id, frames[:frame_count]])
                    self.labels.append(i)

    def __len__(self):
        return len(self.videos) // self.batch_size

    def __getitem__(self, idx):
        batch_videos = self.videos[idx*self.batch_size:(idx+1)*self.batch_size]
        batch_labels = self.labels[idx*self.batch_size:(idx+1)*self.batch_size]

        X_batch, y_batch = [], []
        for cls, vid_id, frames in batch_videos:
            imgs = []
            for f in frames:
                path = os.path.join(self.dataset_path, cls, f)
                img = cv2.imread(path)
                img = cv2.resize(img, self.img_size)
                imgs.append(img / 255.0)
            X_batch.append(np.array(imgs))
        return np.array(X_batch), np.array(batch_labels)

# ---------------- Prepare Data ----------------
train_gen = VideoFrameGenerator(DATASET_PATH, classes, batch_size=BATCH_SIZE)
val_gen = VideoFrameGenerator(DATASET_PATH, classes, batch_size=BATCH_SIZE)  # Simple split for demo

# ---------------- CNN Feature Extractor ----------------
base_cnn = MobileNetV2(weights='imagenet', include_top=False, input_shape=(112,112,3))
x = GlobalAveragePooling2D()(base_cnn.output)
cnn_model = Model(base_cnn.input, x)
cnn_model.trainable = False

# ---------------- CNN + LSTM ----------------
model = Sequential([
    TimeDistributed(cnn_model, input_shape=(FRAME_COUNT, 112,112,3)),
    LSTM(128),
    Dense(64, activation='relu'),
    Dense(len(classes), activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

model.fit(train_gen, validation_data=val_gen, epochs=10)
model.save('model/video_action_model.h5')
print("Model saved successfully!")


# In[1]:


pip install ultralytics opencv-python


# In[1]:


import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os
from collections import deque

# ================== Paths ==================
MODEL_PATH = 'model/video_action_model.h5'
VIDEO_PATH = r"C:\Users\priya\Downloads\archive (27)\Video_Dataset\Tea\WIN_20230831_12_06_49_Pro.mp4"
OUTPUT_FOLDER = r"C:\Users\priya\Downloads\VideoActionOutput"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
OUTPUT_VIDEO = os.path.join(OUTPUT_FOLDER, 'output_video.avi')

# ================== Settings ==================
FRAME_COUNT = 20      # sliding window size for model
IMG_SIZE = (112,112)  # input size for model
SMOOTH_FRAMES = 20    # majority vote buffer size
UPDATE_INTERVAL = 5   # update prediction every N frames

# ================== Load Model ==================
model = load_model(MODEL_PATH)
classes = os.listdir(r"C:\Users\priya\Downloads\Processed_Frames")

# ================== Open Video ==================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise Exception("Cannot open video file. Check path or format!")

ret, frame = cap.read()
height, width = frame.shape[:2]

# ================== Video Writer ==================
out = cv2.VideoWriter(
    OUTPUT_VIDEO,
    cv2.VideoWriter_fourcc(*'XVID'),
    20,  # fps
    (width, height)
)

# ================== Buffers ==================
frame_buffer = []
pred_buffer = deque(maxlen=SMOOTH_FRAMES)
pred_class = "..."
frame_counter = 0

# ================== Prediction Loop ==================
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame_display = frame.copy()
    frame_counter += 1

    # Resize and normalize for model
    img = cv2.resize(frame, IMG_SIZE)
    frame_buffer.append(img / 255.0)
    if len(frame_buffer) > FRAME_COUNT:
        frame_buffer.pop(0)

    # Predict only if we have enough frames and interval reached
    if len(frame_buffer) == FRAME_COUNT and frame_counter % UPDATE_INTERVAL == 0:
        X = np.expand_dims(np.array(frame_buffer), axis=0)  # (1,20,112,112,3)
        preds = model.predict(X, verbose=0)
        pred_label = classes[np.argmax(preds)]
        
        # Update prediction buffer
        pred_buffer.append(pred_label)
        # Majority vote
        pred_class = max(set(pred_buffer), key=pred_buffer.count)

    # Overlay YOLO-style label
    cv2.rectangle(frame_display, (10, 10), (450, 60), (0,255,0), -1)
    cv2.putText(frame_display, f"Action: {pred_class}", (20,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,0), 3)

    # Display and save
    cv2.imshow("Action Recognition", frame_display)
    out.write(frame_display)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"Saved output video: {OUTPUT_VIDEO}")


# In[1]:


import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os
from collections import deque

# ================== Paths ==================
MODEL_PATH = 'model/video_action_model.h5'
VIDEO_PATH = r"C:\Users\priya\Downloads\archive (27)\Video_Dataset\Onion\WIN_20231102_12_18_22_Pro.mp4"
OUTPUT_FOLDER = r"C:\Users\priya\Downloads\VideoActionOutput"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
OUTPUT_VIDEO = os.path.join(OUTPUT_FOLDER, 'output_video.avi')

# ================== Settings ==================
FRAME_COUNT = 20      # sliding window size for model
IMG_SIZE = (112,112)  # input size for model
SMOOTH_FRAMES = 20    # majority vote buffer size
UPDATE_INTERVAL = 5   # update prediction every N frames

# ================== Load Model ==================
model = load_model(MODEL_PATH)
classes = os.listdir(r"C:\Users\priya\Downloads\Processed_Frames")

# ================== Open Video ==================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise Exception("Cannot open video file. Check path or format!")

ret, frame = cap.read()
height, width = frame.shape[:2]

# ================== Video Writer ==================
out = cv2.VideoWriter(
    OUTPUT_VIDEO,
    cv2.VideoWriter_fourcc(*'XVID'),
    20,  # fps
    (width, height)
)

# ================== Buffers ==================
frame_buffer = []
pred_buffer = deque(maxlen=SMOOTH_FRAMES)
pred_class = "..."
frame_counter = 0

# ================== Prediction Loop ==================
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame_display = frame.copy()
    frame_counter += 1

    # Resize and normalize for model
    img = cv2.resize(frame, IMG_SIZE)
    frame_buffer.append(img / 255.0)
    if len(frame_buffer) > FRAME_COUNT:
        frame_buffer.pop(0)

    # Predict only if we have enough frames and interval reached
    if len(frame_buffer) == FRAME_COUNT and frame_counter % UPDATE_INTERVAL == 0:
        X = np.expand_dims(np.array(frame_buffer), axis=0)  # (1,20,112,112,3)
        preds = model.predict(X, verbose=0)
        pred_label = classes[np.argmax(preds)]
        
        # Update prediction buffer
        pred_buffer.append(pred_label)
        # Majority vote
        pred_class = max(set(pred_buffer), key=pred_buffer.count)

    # Overlay YOLO-style label
    cv2.rectangle(frame_display, (10, 10), (450, 60), (0,255,0), -1)
    cv2.putText(frame_display, f"Action: {pred_class}", (20,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,0), 3)

    # Display and save
    cv2.imshow("Action Recognition", frame_display)
    out.write(frame_display)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"Saved output video: {OUTPUT_VIDEO}")


# In[2]:


import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os
from collections import deque

# ================== Paths ==================
MODEL_PATH = 'model/video_action_model.h5'
VIDEO_PATH = r"C:\Users\priya\Downloads\archive (27)\Video_Dataset\Cry\WIN_20231103_10_53_04_Pro.mp4"
OUTPUT_FOLDER = r"C:\Users\priya\Downloads\VideoActionOutput"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
OUTPUT_VIDEO = os.path.join(OUTPUT_FOLDER, 'output_video.avi')

# ================== Settings ==================
FRAME_COUNT = 20      # sliding window size for model
IMG_SIZE = (112,112)  # input size for model
SMOOTH_FRAMES = 20    # majority vote buffer size
UPDATE_INTERVAL = 5   # update prediction every N frames

# ================== Load Model ==================
model = load_model(MODEL_PATH)
classes = os.listdir(r"C:\Users\priya\Downloads\Processed_Frames")

# ================== Open Video ==================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise Exception("Cannot open video file. Check path or format!")

ret, frame = cap.read()
height, width = frame.shape[:2]

# ================== Video Writer ==================
out = cv2.VideoWriter(
    OUTPUT_VIDEO,
    cv2.VideoWriter_fourcc(*'XVID'),
    20,  # fps
    (width, height)
)

# ================== Buffers ==================
frame_buffer = []
pred_buffer = deque(maxlen=SMOOTH_FRAMES)
pred_class = "..."
frame_counter = 0

# ================== Prediction Loop ==================
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame_display = frame.copy()
    frame_counter += 1

    # Resize and normalize for model
    img = cv2.resize(frame, IMG_SIZE)
    frame_buffer.append(img / 255.0)
    if len(frame_buffer) > FRAME_COUNT:
        frame_buffer.pop(0)

    # Predict only if we have enough frames and interval reached
    if len(frame_buffer) == FRAME_COUNT and frame_counter % UPDATE_INTERVAL == 0:
        X = np.expand_dims(np.array(frame_buffer), axis=0)  # (1,20,112,112,3)
        preds = model.predict(X, verbose=0)
        pred_label = classes[np.argmax(preds)]
        
        # Update prediction buffer
        pred_buffer.append(pred_label)
        # Majority vote
        pred_class = max(set(pred_buffer), key=pred_buffer.count)

    # Overlay YOLO-style label
    cv2.rectangle(frame_display, (10, 10), (450, 60), (0,255,0), -1)
    cv2.putText(frame_display, f"Action: {pred_class}", (20,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,0), 3)

    # Display and save
    cv2.imshow("Action Recognition", frame_display)
    out.write(frame_display)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"Saved output video: {OUTPUT_VIDEO}")


# In[4]:


import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os
from collections import deque

# ================== Paths ==================
MODEL_PATH = 'model/video_action_model.h5'
VIDEO_PATH = r"C:\Users\priya\Downloads\archive (27)\Video_Dataset\Fever\WIN_20230901_10_05_26_Pro.mp4"
OUTPUT_FOLDER = r"C:\Users\priya\Downloads\VideoActionOutput"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
OUTPUT_VIDEO = os.path.join(OUTPUT_FOLDER, 'output_video.avi')

# ================== Settings ==================
FRAME_COUNT = 20      # sliding window size for model
IMG_SIZE = (112,112)  # input size for model
SMOOTH_FRAMES = 20    # majority vote buffer size
UPDATE_INTERVAL = 5   # update prediction every N frames

# ================== Load Model ==================
model = load_model(MODEL_PATH)
classes = os.listdir(r"C:\Users\priya\Downloads\Processed_Frames")

# ================== Open Video ==================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise Exception("Cannot open video file. Check path or format!")

ret, frame = cap.read()
height, width = frame.shape[:2]

# ================== Video Writer ==================
out = cv2.VideoWriter(
    OUTPUT_VIDEO,
    cv2.VideoWriter_fourcc(*'XVID'),
    20,  # fps
    (width, height)
)

# ================== Buffers ==================
frame_buffer = []
pred_buffer = deque(maxlen=SMOOTH_FRAMES)
pred_class = "..."
frame_counter = 0

# ================== Prediction Loop ==================
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame_display = frame.copy()
    frame_counter += 1

    # Resize and normalize for model
    img = cv2.resize(frame, IMG_SIZE)
    frame_buffer.append(img / 255.0)
    if len(frame_buffer) > FRAME_COUNT:
        frame_buffer.pop(0)

    # Predict only if we have enough frames and interval reached
    if len(frame_buffer) == FRAME_COUNT and frame_counter % UPDATE_INTERVAL == 0:
        X = np.expand_dims(np.array(frame_buffer), axis=0)  # (1,20,112,112,3)
        preds = model.predict(X, verbose=0)
        pred_label = classes[np.argmax(preds)]
        
        # Update prediction buffer
        pred_buffer.append(pred_label)
        # Majority vote
        pred_class = max(set(pred_buffer), key=pred_buffer.count)

    # Overlay YOLO-style label
    cv2.rectangle(frame_display, (10, 10), (450, 60), (0,255,0), -1)
    cv2.putText(frame_display, f"Action: {pred_class}", (20,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,0), 3)

    # Display and save
    cv2.imshow("Action Recognition", frame_display)
    out.write(frame_display)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"Saved output video: {OUTPUT_VIDEO}")

