# Multimodal ASL Recognition System

> **A two-phase, multimodal deep learning system for American Sign Language recognition — classifying signs from both spoken audio (Speech2Text) and sign-language video (Video2Text) — exposed through two independent REST APIs.**

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Phase 1 — Speech Recognition Model (Audio)](#3-phase-1--speech-recognition-model-audio)
   - 3.1 [Dataset](#31-dataset)
   - 3.2 [Preprocessing Pipeline](#32-preprocessing-pipeline)
   - 3.3 [Model Architecture](#33-model-architecture)
   - 3.4 [Training & Evaluation](#34-training--evaluation)
   - 3.5 [Artifacts](#35-artifacts)
4. [Phase 2 — Sign Language Video Recognition Model (Video)](#4-phase-2--sign-language-video-recognition-model-video)
   - 4.1 [Dataset](#41-dataset)
   - 4.2 [Keypoint Extraction Pipeline](#42-keypoint-extraction-pipeline)
   - 4.3 [Model Architecture](#43-model-architecture)
   - 4.4 [Training & Evaluation](#44-training--evaluation)
   - 4.5 [Artifacts](#45-artifacts)
5. [REST API Reference](#5-rest-api-reference)
   - 5.1 [Audio API](#51-audio-api)
   - 5.2 [Video API](#52-video-api)
6. [Tech Stack](#6-tech-stack)
7. [Project Structure](#7-project-structure)
8. [Setup & Deployment](#8-setup--deployment)
9. [Key Design Decisions](#9-key-design-decisions)

---

## 1. Project Overview

This project delivers an end-to-end **multimodal sign language recognition pipeline** in two phases:

| Phase | Input | Model | Output |
|-------|-------|-------|--------|
| **Phase 1** | `.wav` audio file | 1D CNN | Spoken word category (10 classes) |
| **Phase 2** | `.mp4` sign-language video | Transformer | ASL gloss label (115 classes) |

Both models are served through lightweight **Flask REST APIs** tunneled publicly via **ngrok**, making them instantly accessible from any HTTP client (mobile apps, web frontends, Postman, etc.).

---

## 2. System Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                  CLIENT (HTTP / Postman / App)                │
└──────────┬───────────────────────────────────┬───────────────┘
           │ POST /predict                     │ POST /predict
           ▼                                   ▼
┌──────────────────────┐           ┌───────────────────────────┐
│   Audio API          │           │   Video API               │
│  (Flask + ngrok)     │           │  (Flask + ngrok)          │
│                      │           │                           │
│  1. Load .wav        │           │  1. Save .mp4 to /tmp     │
│  2. MFCC extraction  │           │  2. MediaPipe keypoints   │
│     (13 coeffs)      │           │     (pose + 2 hands)      │
│  3. Normalize + pad  │           │  3. Normalize + pad       │
│     to 23 frames     │           │     to 108 frames         │
│  4. 1D-CNN predict   │           │  4. Transformer predict   │
│  5. JSON response    │           │  5. JSON response         │
└──────────────────────┘           └───────────────────────────┘
```

---

## 3. Phase 1 — Speech Recognition Model (Audio)

### 3.1 Dataset

- **Size:** ~10,000 `.wav` audio recordings
- **Sampling Rate:** 16,000 Hz (resampled uniformly)
- **Classes:** 10 semantic word categories

| # | Category |
|---|----------|
| 1 | Basic Everyday Words |
| 2 | Time & Questions |
| 3 | Politeness & Emotions |
| 4 | Health & Safety |
| 5 | Travel & Places |
| 6 | Money & Shopping |
| 7 | Public & Emergency |
| 8 | Family & Daily Life |
| 9 | Education |
| 10 | Food |

### 3.2 Preprocessing Pipeline

```
Raw .wav
   │
   ▼
librosa.load(sr=16000)          ← Resample to 16 kHz
   │
   ▼
MFCC Extraction                 ← n_mfcc=13, shape: (T, 13)
   │
   ▼
StandardScaler.transform()      ← Fit on all training frames
   │
   ▼
Pad / Trim to MAX_LEN=23        ← 95th percentile of frame lengths
   │
   ▼
Shape: (1, 23, 13)              ← Ready for 1D-CNN
```

**Key parameters:**

| Parameter | Value |
|-----------|-------|
| Sampling rate | 16,000 Hz |
| MFCC coefficients | 13 |
| Max sequence length | 23 frames |
| Normalization | `StandardScaler` (global, fitted on all training frames) |
| Padding strategy | Zero-pad short sequences; trim long sequences |

Parallel audio loading was implemented using Python's `multiprocessing.dummy.Pool` for faster dataset ingestion.

### 3.3 Model Architecture

A lightweight **1D Convolutional Neural Network** designed for speed and efficiency on short audio clips:

```
Input: (23, 13)
  │
  ├─ Conv1D(64, kernel=3, relu)
  ├─ BatchNormalization
  ├─ MaxPooling1D(pool=2)
  │
  ├─ Conv1D(128, kernel=3, relu)
  ├─ BatchNormalization
  ├─ MaxPooling1D(pool=2)
  │
  ├─ Flatten
  ├─ Dense(128, relu)
  ├─ Dropout(0.5)
  │
  └─ Dense(10, softmax)          ← 10 word categories
```

- **Optimizer:** Adam
- **Loss:** Sparse Categorical Crossentropy
- **Metrics:** Accuracy

### 3.4 Training & Evaluation

| Split | Ratio | Strategy |
|-------|-------|----------|
| Train | 80% | Stratified |
| Validation | 10% | Stratified |
| Test | 10% | Stratified |

- **Epochs:** 30
- **Batch size:** 64
- **Callback:** `ModelCheckpoint` — saves best model on `val_accuracy`

### 3.5 Artifacts

| File | Description |
|------|-------------|
| `model.keras` | Trained 1D-CNN model |
| `scaler.pkl` | Fitted `StandardScaler` for MFCC normalization |
| `encoder.pkl` | `LabelEncoder` mapping class index → word label |

---

## 4. Phase 2 — Sign Language Video Recognition Model (Video)

### 4.1 Dataset

Based on the **WLASL (Word-Level American Sign Language)** dataset:

- **Total videos:** 807 `.mp4` clips
- **Classes:** 115 ASL gloss labels
- **Split:** 692 train / 115 test (stratified — 1 test video per class guaranteed)
- **Average videos per label:** ~7 (train), 1 (test)

Class imbalance was handled via **`compute_class_weight('balanced')`** passed directly to `model.fit()`.

### 4.2 Keypoint Extraction Pipeline

Each video frame is processed with **MediaPipe Tasks** to extract skeletal landmarks:

```
Video (.mp4)
   │
   ▼
cv2.VideoCapture → frame-by-frame
   │
   ├─ PoseLandmarker   → 33 landmarks × (x, y, z) = 99 values
   ├─ HandLandmarker   → left hand:  21 × 3 = 63 values
   └─ HandLandmarker   → right hand: 21 × 3 = 63 values
   │
   ▼
Concatenate per frame: [pose | left_hand | right_hand] = 225 values
   │
   ▼
Stack all frames → shape: (T, 225)
   │
   ▼
StandardScaler.transform()      ← Fit on all training frames
   │
   ▼
Pad / Trim to MAX_SEQ_LEN=108   ← 95th percentile of video lengths
   │
   ▼
Shape: (1, 108, 225)            ← Ready for Transformer
```

**Key parameters:**

| Parameter | Value |
|-----------|-------|
| Pose landmarks | 33 |
| Hand landmarks per hand | 21 |
| Keypoint dimension | 225 (33+21+21) × 3 |
| Max sequence length | 108 frames |
| Normalization | `StandardScaler` (global) |
| Missing landmark fallback | Zero vector |

### 4.3 Model Architecture

A **Transformer Encoder** with positional embeddings, designed for temporal sequence classification:

```
Input: (108, 225)
  │
  ├─ Dense(128)                  ← Project to d_model
  ├─ + Positional Embedding(108, 128)
  │
  ├─ [× 3 Transformer Blocks]
  │   ├─ MultiHeadAttention(heads=4, key_dim=32)
  │   ├─ Dropout(0.2)
  │   ├─ LayerNorm (residual)
  │   ├─ Dense(256, relu)        ← Feed-forward
  │   ├─ Dense(128)
  │   ├─ Dropout(0.2)
  │   └─ LayerNorm (residual)
  │
  ├─ GlobalAveragePooling1D
  ├─ Dense(128, relu)
  ├─ Dropout(0.2)
  │
  └─ Dense(115, softmax)         ← 115 ASL glosses
```

**Architecture parameters:**

| Parameter | Value |
|-----------|-------|
| d_model | 128 |
| Attention heads | 4 |
| Feed-forward dim | 256 |
| Transformer blocks | 3 |
| Dropout | 0.2 |
| Optimizer | Adam (lr=1e-3) |

### 4.4 Training & Evaluation

- **Epochs:** 80 (with early stopping, patience=10)
- **Batch size:** 32
- **Validation split:** 10% of training set
- **Callbacks:**
  - `ModelCheckpoint` — saves best model on `val_accuracy`
  - `EarlyStopping` — patience=10, restores best weights
  - `ReduceLROnPlateau` — factor=0.5, patience=5, min_lr=1e-6

### 4.5 Artifacts

| File | Description |
|------|-------------|
| `video_transformer_model.keras` | Trained Transformer model |
| `video_keypoint_scaler.pkl` | Fitted `StandardScaler` for keypoint normalization |
| `video_label_encoder.pkl` | `LabelEncoder` mapping class index → ASL gloss |
| `pose_landmarker.task` | MediaPipe Pose Landmarker model (lite, float16) |
| `hand_landmarker.task` | MediaPipe Hand Landmarker model (float16) |

---

## 5. REST API Reference

Both APIs share the same endpoint pattern. Each is served on `localhost:5000` and exposed publicly via **ngrok**.

### 5.1 Audio API

**Base URL:** `https://<ngrok-subdomain>.ngrok-free.app`

#### `GET /`
Health check.

**Response:**
```
Speech Recognition API is running
```

---

#### `POST /predict`

Classify a spoken audio file into one of 10 word categories.

**Request:**

```http
POST /predict
Content-Type: multipart/form-data

file: <audio.wav>
```

**Response (success):**

```json
{
  "prediction": "Food",
  "confidence": 0.987654
}
```

**Response (error):**

```json
{
  "error": "No file uploaded"
}
```

**cURL example:**

```bash
curl -X POST https://<ngrok-url>/predict \
  -F "file=@audio_sample.wav"
```

**Processing steps on each request:**
1. Receive `.wav` file via multipart form
2. Load with `librosa` at 16 kHz
3. Extract 13 MFCCs, normalize with saved scaler
4. Pad/trim to 23 frames
5. Run 1D-CNN inference
6. Decode prediction with `LabelEncoder`
7. Return label + confidence

---

### 5.2 Video API

**Base URL:** `https://<ngrok-subdomain>.ngrok-free.app`

#### `GET /`
Health check.

**Response:**
```
Video2Text API is running
```

---

#### `POST /predict`

Classify a sign-language video clip into one of 115 ASL glosses.

**Request:**

```http
POST /predict
Content-Type: multipart/form-data

file: <video.mp4>
```

**Response (success):**

```json
{
  "prediction": "help",
  "confidence": 0.923100
}
```

**Response (error — no file):**

```json
{
  "error": "No file uploaded"
}
```

**Response (error — keypoint failure):**

```json
{
  "error": "Keypoint extraction failed"
}
```

**cURL example:**

```bash
curl -X POST https://<ngrok-url>/predict \
  -F "file=@sign_video.mp4"
```

**Processing steps on each request:**
1. Receive `.mp4` file, save to `/tmp/`
2. Extract MediaPipe pose + hand keypoints frame-by-frame
3. Normalize with saved scaler, pad/trim to 108 frames
4. Run Transformer inference
5. Decode prediction with `LabelEncoder`
6. Clean up temp file
7. Return label + confidence

---

## 6. Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3 |
| Deep Learning | TensorFlow / Keras |
| Audio Processing | Librosa, SoundFile |
| Video Processing | OpenCV, MediaPipe Tasks |
| Feature Engineering | NumPy, Scikit-learn |
| API Framework | Flask |
| Tunneling | Ngrok |
| Data Analysis | Pandas, Matplotlib, Seaborn |
| Training Environment | Google Colab (T4 GPU) |
| Model Storage | Google Drive |

---

## 7. Project Structure

```
Multimodal-ASL/
│
├── Phase1_Audio/
│   ├── Notebook_1.ipynb              # Training notebook — Speech2Text
│   ├── Speech2Text-10K/
│   │   ├── model.keras
│   │   ├── scaler.pkl
│   │   └── encoder.pkl
│   └── API/
│       └── audio_api.py              # Flask app — Audio Model API
│
├── Phase2_Video/
│   ├── Copy_of_Video2Text_1.ipynb    # Training notebook — Video2Text
│   ├── WLASL_Model/
│   │   ├── video_transformer_model.keras
│   │   ├── video_keypoint_scaler.pkl
│   │   ├── video_label_encoder.pkl
│   │   ├── pose_landmarker.task
│   │   └── hand_landmarker.task
│   └── API/
│       └── video_api.py              # Flask app — Video Model API
│
└── Multimodal_ASL_API.ipynb          # Combined API notebook (both APIs)
```

---

## 8. Setup & Deployment

### Prerequisites

```bash
pip install flask librosa soundfile pyngrok tensorflow \
            mediapipe opencv-python-headless
```

### Running the Audio API

```python
# 1. Set ngrok auth token
ngrok.set_auth_token("YOUR_TOKEN")

# 2. Load artifacts from Drive / local path
model         = tf.keras.models.load_model("path/to/model.keras")
scaler        = pickle.load(open("path/to/scaler.pkl", "rb"))
label_encoder = pickle.load(open("path/to/encoder.pkl", "rb"))

# 3. Start server (ngrok tunnel is created automatically)
app.run()
```

### Running the Video API

```python
# 1. Set ngrok auth token + kill previous tunnels
ngrok.set_auth_token("YOUR_TOKEN")
ngrok.kill()

# 2. Load all artifacts
model         = tf.keras.models.load_model("path/to/video_transformer_model.keras")
scaler        = pickle.load(open("path/to/video_keypoint_scaler.pkl", "rb"))
label_encoder = pickle.load(open("path/to/video_label_encoder.pkl", "rb"))

# 3. Start server
app.run()
```

> **Note:** Both APIs run on port 5000. Run them in separate Colab sessions or runtimes to avoid port conflicts.

---

## 9. Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **1D-CNN for audio** | Fast, parameter-efficient for short fixed-length MFCC sequences |
| **Transformer for video** | Self-attention captures long-range temporal dependencies in sign sequences better than RNNs |
| **MediaPipe keypoints instead of raw frames** | 225-dimensional keypoint vectors are ~100× smaller than raw video frames, enabling faster training and inference with no loss of sign-relevant information |
| **95th percentile for MAX_LEN** | Balances coverage of most samples while avoiding extreme padding from rare outlier videos |
| **Class weights for video model** | Corrects bias introduced by imbalanced classes in the WLASL dataset |
| **Zero-vector fallback for missing landmarks** | Prevents pipeline crashes when MediaPipe fails to detect a hand or pose in a frame |
| **Artifacts saved as `.pkl`** | Ensures scaler and encoder transformations are perfectly reproducible at inference time |
| **Ngrok tunnel** | Provides instant public HTTPS URL from a Colab GPU runtime without infrastructure setup |

---

*Built with TensorFlow · MediaPipe · Flask · Ngrok*
