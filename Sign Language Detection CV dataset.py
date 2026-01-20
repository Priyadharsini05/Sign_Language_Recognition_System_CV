#!/usr/bin/env python
# coding: utf-8

# In[1]:


import cv2
import os
from tqdm import tqdm

DATASET_PATH = r"C:\Users\priya\Downloads\archive (27)\Video_Dataset"
OUTPUT_PATH = r"C:\Users\priya\Downloads\Processed_Frames"

os.makedirs(OUTPUT_PATH, exist_ok=True)
classes = os.listdir(DATASET_PATH)

for cls in classes:
    class_path = os.path.join(DATASET_PATH, cls)
    output_class_path = os.path.join(OUTPUT_PATH, cls)
    os.makedirs(output_class_path, exist_ok=True)

    for video in tqdm(os.listdir(class_path), desc=f"Processing {cls}"):
        video_path = os.path.join(class_path, video)
        cap = cv2.VideoCapture(video_path)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames_to_extract = 20  # choose 20 frames per video
        interval = frame_count // frames_to_extract

        count, saved = 0, 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if count % interval == 0 and saved < frames_to_extract:
                frame = cv2.resize(frame, (224, 224))
                frame_name = f"{video[:-4]}_frame{saved}.jpg"
                cv2.imwrite(os.path.join(output_class_path, frame_name), frame)
                saved += 1
            count += 1
        cap.release()


# In[ ]:


import numpy as np
import os
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, TimeDistributed, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing import image
from sklearn.model_selection import train_test_split

# Parameters
FRAME_COUNT = 20
IMAGE_SIZE = (224, 224)
DATASET_PATH = r"C:\Users\priya\Downloads\Processed_Frames"

classes = os.listdir(DATASET_PATH)
label_dict = {cls: i for i, cls in enumerate(classes)}

# Function to load sequence of frames for each video
def load_sequences(base_path):
    X, y = [], []
    for cls in classes:
        files = sorted(os.listdir(os.path.join(base_path, cls)))
        videos = {}
        for f in files:
            vid_id = f.split('_frame')[0]
            videos.setdefault(vid_id, []).append(os.path.join(base_path, cls, f))
        for vid_id, frames in videos.items():
            if len(frames) < FRAME_COUNT:
                continue
            frames = frames[:FRAME_COUNT]
            imgs = [image.img_to_array(image.load_img(f, target_size=IMAGE_SIZE)) / 255.0 for f in frames]
            X.append(np.array(imgs))
            y.append(label_dict[cls])
    return np.array(X), np.array(y)

X, y = load_sequences(DATASET_PATH)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature extractor
cnn_base = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
cnn_out = GlobalAveragePooling2D()(cnn_base.output)
cnn_model = Model(inputs=cnn_base.input, outputs=cnn_out)

# Freeze base CNN
cnn_model.trainable = False

# CNN + LSTM model
model = Sequential([
    TimeDistributed(cnn_model, input_shape=(FRAME_COUNT, 224, 224, 3)),
    LSTM(128, return_sequences=False),
    Dense(64, activation='relu'),
    Dense(len(classes), activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=10, batch_size=4)
model.save('video_action_model.h5')


# In[ ]:





# In[ ]:





# In[ ]:




