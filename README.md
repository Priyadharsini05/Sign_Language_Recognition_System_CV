# Video Action Recognition Using CNN-LSTM

A deep learning-based video action recognition system that classifies video sequences using **MobileNetV2 for spatial feature extraction and LSTM for temporal sequence modeling**. The system processes video frames in sliding windows, predicts action classes, applies temporal prediction smoothing, and generates annotated output videos.

## Overview

Recognizing actions in videos requires analyzing both spatial information within individual frames and temporal relationships between consecutive frames.

This project implements a CNN-LSTM architecture that combines a pretrained convolutional neural network with a recurrent neural network to learn representations of video sequences and classify them into predefined action categories.

The pipeline uses MobileNetV2, pretrained on ImageNet, as a frozen feature extractor. Its frame-level features are processed by an LSTM network to capture temporal dependencies before a fully connected classification head predicts the action class.

During inference, the system processes video frames using a sliding window and updates predictions periodically. A majority-voting mechanism over recent predictions helps reduce frame-to-frame classification fluctuations.

## Key Features

- **CNN-based Spatial Feature Extraction:** Uses pretrained MobileNetV2 to extract visual representations from individual video frames.
- **Temporal Sequence Modeling:** Applies an LSTM layer to learn temporal dependencies across consecutive frames.
- **Transfer Learning:** Reuses ImageNet-pretrained visual features while training the sequence-classification layers.
- **Sequence-Based Classification:** Processes 20 consecutive frames per prediction window.
- **Sliding-Window Inference:** Maintains a rolling frame buffer for continuous video analysis.
- **Prediction Smoothing:** Applies majority voting over recent predictions to stabilize the displayed action label.
- **Video Annotation:** Overlays predicted action labels onto the original video frames.
- **Output Video Generation:** Saves the annotated video using OpenCV's video-writing functionality.

## Model Architecture

The model consists of four primary components:

| Component | Implementation | Purpose |
|---|---|---|
| Frame Input | 20 × 112 × 112 × 3 | Receives a sequence of 20 RGB-format image tensors |
| Spatial Feature Extractor | MobileNetV2 | Extracts spatial features from individual frames |
| Temporal Encoder | LSTM (128 units) | Models temporal dependencies across frame-level features |
| Classification Head | Dense (64 units, ReLU) | Learns a task-specific intermediate representation |
| Output Layer | Dense (N classes, Softmax) | Produces class probabilities |

Here, `N` represents the number of action classes in the dataset.

### Architecture Flow

```text
Input Video
    │
    ▼
Video Frame Extraction
    │
    ▼
Frame Resizing (112 × 112)
    │
    ▼
Pixel Normalization
    │
    ▼
20-Frame Sequence
    │
    ▼
TimeDistributed(MobileNetV2)
    │
    ▼
Global Average Pooling
    │
    ▼
LSTM (128 Units)
    │
    ▼
Dense Layer (64 Units, ReLU)
    │
    ▼
Softmax Classification Layer
    │
    ▼
Predicted Action Class
```

### Spatial Feature Extraction

MobileNetV2 is initialized with ImageNet-pretrained weights and configured with `include_top=False`, removing its original classification head.

Global average pooling converts the convolutional feature maps into compact feature vectors.

The CNN is wrapped in a `TimeDistributed` layer, allowing the same feature extractor to process each frame in the input sequence independently.

The feature extractor is frozen during training, reducing the number of trainable parameters.

### Temporal Sequence Modeling

The LSTM receives the sequence of frame-level feature vectors and learns temporal patterns across the video clip.

This allows the model to use information from multiple frames rather than classifying each frame independently.

### Classification

The LSTM output is passed through a 64-unit fully connected layer with ReLU activation, followed by a softmax output layer.

The model is trained using the Adam optimizer and sparse categorical cross-entropy loss.

## Technology Stack

| Technology | Application |
|---|---|
| Python | Core implementation |
| TensorFlow / Keras | Model construction, training, and inference |
| MobileNetV2 | Pretrained CNN feature extraction |
| LSTM | Temporal sequence modeling |
| OpenCV | Video decoding, frame preprocessing, annotation, and encoding |
| NumPy | Numerical operations and sequence construction |
| Scikit-learn | Imported for dataset splitting utilities |

## Dataset Organization

The training pipeline expects a directory containing one subdirectory per action class. Each class directory contains the preprocessed frames extracted from its source videos.

```text
Processed_Frames/
├── Tea/
│   ├── video_001_frame001.jpg
│   ├── video_001_frame002.jpg
│   ├── video_001_frame003.jpg
│   └── ...
├── Onion/
│   ├── video_002_frame001.jpg
│   ├── video_002_frame002.jpg
│   └── ...
├── Cry/
│   └── ...
├── Fever/
│   └── ...
└── ...
```

The class names shown above are examples based on the action categories used in the inference scripts. The actual classes depend on the dataset.

### Frame Grouping

The data generator groups frame filenames using the video identifier extracted from the filename prefix preceding `_frame`.

A video sequence is included only if at least 20 frames are available. The first 20 frames in each grouped sequence are selected for training.

**Important:** The frame filenames must consistently encode their source video identifiers. Frames from the same video must be grouped together correctly.

## Installation

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd <your-repository-name>
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

On Linux or macOS:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install tensorflow opencv-python numpy scikit-learn
```

The inference implementation uses standard OpenCV functionality. The `ultralytics` package is not required by the supplied code because the current implementation performs classification using a CNN-LSTM model rather than a YOLO detector.

## Training

Update the dataset path in the training script:

```python
DATASET_PATH = r"path/to/Processed_Frames"
```

Configure the training parameters:

```python
BATCH_SIZE = 2
FRAME_COUNT = 20
IMG_SIZE = (112, 112)
```

The model is initialized using pretrained MobileNetV2 weights:

```python
base_cnn = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(112, 112, 3)
)
```

The CNN feature extractor is then frozen:

```python
cnn_model = Model(
    base_cnn.input,
    GlobalAveragePooling2D()(base_cnn.output)
)

cnn_model.trainable = False
```

The CNN-LSTM classifier is constructed and compiled:

```python
model = Sequential([
    TimeDistributed(
        cnn_model,
        input_shape=(FRAME_COUNT, 112, 112, 3)
    ),
    LSTM(128),
    Dense(64, activation="relu"),
    Dense(len(classes), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
```

Start training:

```python
model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10
)
```

After training, the model is saved to:

```text
model/video_action_model.h5
```

Ensure that the `model/` directory exists before saving.

## Video Inference

The inference pipeline loads the trained model and processes an input video frame by frame.

Configure the paths in the inference script:

```python
MODEL_PATH = "model/video_action_model.h5"
VIDEO_PATH = "path/to/input_video.mp4"
OUTPUT_FOLDER = "path/to/output"
```

### Inference Parameters

| Parameter | Value | Description |
|---|---:|---|
| `FRAME_COUNT` | 20 | Number of frames in each prediction window |
| `IMG_SIZE` | 112 × 112 | Input spatial dimensions |
| `SMOOTH_FRAMES` | 20 | Maximum number of recent predictions retained |
| `UPDATE_INTERVAL` | 5 frames | Prediction update interval |

### Inference Pipeline

1. Load the trained CNN-LSTM model.
2. Open the input video using OpenCV.
3. Resize each frame to 112 × 112 pixels.
4. Normalize pixel values to the range [0, 1].
5. Maintain a rolling buffer containing the latest 20 frames.
6. Run model inference every five video frames once the buffer is full.
7. Select the class with the highest predicted probability.
8. Apply majority voting over recent predictions.
9. Overlay the selected action label on the video frame.
10. Display the annotated video and save it as an AVI file.

The output is written to:

```text
VideoActionOutput/
└── output_video.avi
```

Press `q` to exit the video display.

**Note:** The current inference script processes one input video per execution. The output filename is reused across runs, so an existing output video may be overwritten.

## Configuration and Reproducibility

Before running the project, verify the following:

- The dataset directory contains valid class subdirectories.
- Frame filenames use a consistent video-ID naming convention.
- Each training sequence contains at least 20 frames.
- The saved model architecture and preprocessing pipeline match the inference implementation.
- The class ordering used during inference matches the ordering used during training.
- The output directory exists or is created before saving.
- The input video can be opened by OpenCV.

For reproducible experiments, record the class-to-index mapping and use the same mapping when loading the model for inference.

## Current Implementation Limitations

- **Validation split:** The current code creates training and validation generators from the same dataset without separating the underlying videos. Consequently, the reported validation accuracy is not a reliable measure of generalization.
- **Frame ordering:** Frames are collected using `os.listdir()`, which does not guarantee chronological ordering. Frames should be sorted by their numeric frame indices before constructing sequences.
- **Preprocessing consistency:** MobileNetV2 normally uses its application-specific `preprocess_input` function. The current implementation instead divides pixel values by 255.0. Training and inference use the same normalization, but the preprocessing strategy should be evaluated and standardized.
- **Dataset coverage:** Only videos with at least 20 extracted frames are included, and only the first 20 frames from each video are selected during training.
- **Class mapping:** `os.listdir()` does not guarantee a stable class order. The class-to-index mapping should be saved during training and reused during inference.
- **Incomplete batches:** The generator uses integer division in `__len__()`, so videos remaining after the last complete batch are omitted.
- **Training configuration:** The current model uses a fixed batch size of 2 and trains for 10 epochs. These parameters have not been established as optimal.
- **Inference performance:** The CNN-LSTM processes the full 20-frame sequence at each prediction update. Actual throughput depends on the hardware, video resolution, and model execution time.
- **Prediction smoothing:** Majority voting reduces fluctuations in predicted labels but can delay the recognition of transitions between actions.
- **Video writer configuration:** The output uses the XVID codec at a fixed 20 FPS. The generated video's timing may differ from the source video's original frame rate.

These limitations should be addressed before using validation metrics to compare model performance or claiming production-level real-time performance.

## Potential Improvements

- Implement a video-level train/validation/test split to prevent data leakage.
- Sort frames chronologically and sample frames across the entire video.
- Use MobileNetV2-specific preprocessing and apply it consistently.
- Save and reload the class-to-index mapping alongside the trained model.
- Add precision, recall, F1-score, and confusion-matrix evaluation.
- Experiment with CNN fine-tuning, different sequence lengths, and alternative temporal architectures.
- Optimize inference using frame sampling, batching, or feature caching where appropriate.
- Preserve source-video frame rate and resolution in generated output.
- Add confidence scores and configurable prediction thresholds.
- Package the inference pipeline into a reusable command-line application or API.

## Applications

The CNN-LSTM approach can be adapted to:

- Video-based activity and action classification.
- Gesture and movement recognition.
- Human activity analysis.
- Temporal pattern recognition in video sequences.
- Video understanding research and prototyping.

The actual applicability and accuracy depend on the dataset, label definitions, and experimental evaluation.

## License

Add a license file to specify the terms under which this project may be used, modified, and distributed.

## Author

**Priyadharsini M.**

B.Tech — Computer Science and Engineering  
Specialization: Artificial Intelligence and Data Analytics
