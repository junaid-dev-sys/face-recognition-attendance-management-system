# Face Recognition Attendance System

An automated attendance tracking system powered by deep learning-based face recognition. The system uses a multi-stage computer vision pipeline — face detection via **MTCNN**, identity encoding via **FaceNet (InceptionResnetV1)**, and real-time similarity search via **Qdrant vector database** — to identify registered individuals and log attendance without any manual input.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [AI/ML Pipeline](#aiml-pipeline)
  - [Stage 1: Face Detection (MTCNN)](#stage-1-face-detection-mtcnn)
  - [Stage 2: Face Embedding (FaceNet)](#stage-2-face-embedding-facenet)
  - [Stage 3: Vector Similarity Search (Qdrant)](#stage-3-vector-similarity-search-qdrant)
- [System Design](#system-design)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)

---

## Architecture Overview

```
                         ┌──────────────────────────────────────────────────┐
                         │              Input Image                        │
                         │         (Webcam / File Upload)                   │
                         └──────────────────┬───────────────────────────────┘
                                            │
                                            ▼
                         ┌──────────────────────────────────────────────────┐
                         │         STAGE 1: Face Detection                 │
                         │                                                  │
                         │   MTCNN (Multi-task Cascaded CNN)                │
                         │   ├── Proposal Network (P-Net)                  │
                         │   ├── Refine Network (R-Net)                    │
                         │   └── Output Network (O-Net)                    │
                         │                                                  │
                         │   Output: Bounding Boxes + Confidence Scores    │
                         │   Threshold: > 0.9 confidence                   │
                         └──────────────────┬───────────────────────────────┘
                                            │
                                            ▼
                         ┌──────────────────────────────────────────────────┐
                         │         STAGE 2: Face Embedding                 │
                         │                                                  │
                         │   InceptionResnetV1 (pretrained on VGGFace2)    │
                         │   ├── Deep CNN with Inception + ResNet blocks   │
                         │   ├── Input: 160x160 normalized face tensor     │
                         │   └── Output: 512-dimensional embedding vector  │
                         │                                                  │
                         │   Inference mode (torch.no_grad)                │
                         └──────────────────┬───────────────────────────────┘
                                            │
                                            ▼
                         ┌──────────────────────────────────────────────────┐
                         │         STAGE 3: Vector Similarity Search       │
                         │                                                  │
                         │   Qdrant Vector Database                        │
                         │   ├── Distance Metric: Cosine Similarity        │
                         │   ├── Index: 512-dim vector space               │
                         │   └── Fallback: File-based brute-force search   │
                         │                                                  │
                         │   Match Threshold: ≤ 0.7 cosine distance        │
                         └──────────────────┬───────────────────────────────┘
                                            │
                              ┌──────────────┴──────────────┐
                              ▼                             ▼
                    ┌──────────────────┐          ┌──────────────────┐
                    │   Match Found    │          │   No Match       │
                    │                  │          │                  │
                    │  Log Attendance  │          │  Reject & Notify │
                    │  (CSV + Pandas)  │          │  "Register First"│
                    └──────────────────┘          └──────────────────┘
```

---

## AI/ML Pipeline

### Stage 1: Face Detection (MTCNN)

**Model:** Multi-task Cascaded Convolutional Networks (MTCNN)
**Source:** `facenet-pytorch` library
**File:** `src/face_detection.py`

MTCNN is a three-stage cascaded CNN framework designed for joint face detection and alignment. Each stage progressively refines candidate face regions:

| Stage | Network | Purpose |
|-------|---------|---------|
| 1 | P-Net (Proposal) | Generates candidate face windows at multiple scales using a shallow FCN |
| 2 | R-Net (Refine) | Filters false positives and refines bounding box coordinates |
| 3 | O-Net (Output) | Final refinement with facial landmark localization |

**Configuration used in this project:**

```python
MTCNN(
    keep_all=True,          # Detect all faces in frame, not just the largest
    device=device,          # GPU acceleration when available (CUDA)
    select_largest=False,   # No size bias in detection
    min_face_size=20        # Minimum detectable face: 20x20 pixels
)
```

**Detection pipeline:**
1. The input image is rescaled into an image pyramid to handle faces at different scales
2. P-Net scans each scale level with a 12x12 sliding window to produce candidate regions
3. R-Net and O-Net progressively filter and refine candidates using deeper architectures
4. Non-maximum suppression (NMS) removes overlapping detections
5. Detections with confidence below **0.9** are discarded

**Why MTCNN over alternatives:**
- Provides both detection and alignment in a single forward pass
- Handles multiple faces at varying scales in a single image
- Lightweight enough for real-time inference on CPU
- Well-established accuracy on standard benchmarks (FDDB, WIDER FACE)

---

### Stage 2: Face Embedding (FaceNet)

**Model:** InceptionResnetV1
**Pretrained on:** VGGFace2 dataset (3.31M images, 9,131 identities)
**File:** `src/embedding.py`

The embedding model maps a detected face into a compact 512-dimensional vector in a learned metric space, where:
- **Faces of the same person** cluster close together (low cosine distance)
- **Faces of different people** are pushed far apart (high cosine distance)

This property is achieved through **triplet loss** training on the VGGFace2 dataset, which optimizes the constraint:

```
||f(anchor) - f(positive)||² + margin < ||f(anchor) - f(negative)||²
```

**Model architecture:**

InceptionResnetV1 combines two key deep learning innovations:

1. **Inception modules** — parallel convolutions at multiple kernel sizes (1x1, 3x3, 5x5) within the same layer, allowing the network to capture facial features at different spatial scales simultaneously
2. **Residual connections** — skip connections that mitigate vanishing gradient problems, enabling a much deeper network (hundreds of layers) without degradation

**Embedding generation:**

```python
face_tensor = face_tensor.unsqueeze(0)       # Add batch dimension: [3, 160, 160] → [1, 3, 160, 160]

with torch.no_grad():                         # Disable gradient computation (inference only)
    embedding = model(face_tensor)             # Forward pass → [1, 512]

embedding = embedding.cpu().numpy().flatten()  # Convert to NumPy array → (512,)
```

The resulting 512-D vector is a numerically stable, rotation- and illumination-invariant representation of a face's identity.

---

### Stage 3: Vector Similarity Search (Qdrant)

**Database:** Qdrant (vector similarity search engine)
**Fallback:** File-based brute-force search with NumPy
**File:** `src/database.py`

Face recognition is fundamentally a **nearest neighbor search problem** in high-dimensional space. Given a query embedding, the system finds the stored embedding with the smallest cosine distance.

**Cosine distance formula:**

```
cosine_distance(a, b) = 1 - (a · b) / (||a|| × ||b||)
```

Where:
- `a · b` is the dot product of vectors a and b
- `||a||` and `||b||` are their L2 norms
- A distance of **0** means identical vectors (same person)
- A distance of **1** means orthogonal vectors (completely different)

**Why Qdrant over brute-force search:**

| Aspect | Brute-Force (NumPy) | Qdrant |
|--------|-------------------|--------|
| Time Complexity | O(n) per query | O(log n) with HNSW indexing |
| Scalability | Degrades with dataset size | Handles millions of vectors |
| Persistence | Manual file I/O | Built-in storage engine |
| Filtering | Manual iteration | Native payload filtering |

**Qdrant collection configuration:**

```python
VectorParams(
    size=512,                # Matches FaceNet embedding dimensionality
    distance=Distance.COSINE # Cosine similarity metric
)
```

**Dual storage strategy:**
- **Primary:** Qdrant vector database — optimized approximate nearest neighbor (ANN) search using HNSW (Hierarchical Navigable Small World) graphs
- **Fallback:** File-based `.npy` embeddings with linear scan — ensures the system remains functional if Qdrant is unavailable

**Match decision:**
- Qdrant returns a similarity score (higher = more similar). A match is accepted if `score >= 0.3` (i.e., `1.0 - 0.7 threshold`)
- File-based search returns cosine distance directly. A match is accepted if `distance <= 0.7`

---

## System Design

### Registration Flow

```
User provides (ID, Name, Photo)
        │
        ▼
  Image Preprocessing (BGR → RGB conversion via OpenCV)
        │
        ▼
  MTCNN detects face → returns bounding box + confidence
        │
        ▼
  MTCNN extracts aligned face → 160x160 normalized tensor
        │
        ▼
  InceptionResnetV1 → 512-D embedding vector
        │
        ├──→ Qdrant: upsert(vector, payload={user_id, name})
        ├──→ File:   save as models/embeddings/{user_id}.npy
        ├──→ JSON:   save as models/embeddings/{user_id}_info.json
        └──→ Image:  save as data/registered_users/{user_id}_{timestamp}.jpg
```

### Attendance Flow

```
Live face capture (webcam frame or uploaded image)
        │
        ▼
  MTCNN detection (confidence > 0.9 filter)
        │
        ▼
  Face extraction → 160x160 tensor
        │
        ▼
  InceptionResnetV1 → 512-D query embedding
        │
        ▼
  Qdrant search (top-1 nearest neighbor, cosine metric)
        │
        ├── Score >= 0.3 → Identity confirmed
        │       │
        │       ▼
        │   Check CSV log for today
        │       ├── New entry → Write (user_id, name, first_seen, last_seen)
        │       └── Existing  → Update last_seen timestamp
        │
        └── Score < 0.3 → "No matching face found. Please register first."
```

### Key Design Decisions

- **Single embedding per identity** — one registration photo produces one embedding. This keeps the system simple but means recognition accuracy depends on registration photo quality.
- **First-face policy** — when multiple faces are detected, only the first (most confident) face is processed. This avoids ambiguity in single-user attendance scenarios.
- **GPU-aware inference** — all PyTorch models automatically use CUDA when available, falling back to CPU. No code changes needed between environments.
- **Graceful degradation** — if Qdrant is unreachable, the system falls back to file-based search transparently. Attendance logging uses flat CSV files, avoiding hard database dependencies.

---

## Project Structure

```
attendance_management/
│
├── app.py                          # Flask application and route handlers
│
├── src/
│   ├── face_detection.py           # MTCNN face detector wrapper
│   ├── embedding.py                # InceptionResnetV1 embedding generator
│   ├── database.py                 # Qdrant vector DB + file-based fallback
│   ├── attendance.py               # CSV-based attendance logging (Pandas)
│   └── utils.py                    # Image I/O and preprocessing utilities
│
├── templates/                      # Jinja2 HTML templates (Bootstrap 5)
│   ├── index.html
│   ├── register.html
│   ├── attendance.html
│   ├── users.html
│   └── reports.html
│
├── models/
│   └── embeddings/                 # Stored face embeddings (.npy) and metadata (.json)
│
├── data/
│   ├── registered_users/           # Reference face images from registration
│   └── attendance_logs/            # Daily attendance CSVs (attendance_YYYYMMDD.csv)
│
└── requirements.txt
```

---

## Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Face Detection | MTCNN (facenet-pytorch) | Localize and align faces in images |
| Face Encoding | InceptionResnetV1 / VGGFace2 | Generate 512-D identity embeddings |
| Deep Learning | PyTorch 2.2 | Model inference runtime |
| Vector Search | Qdrant 1.14 | Approximate nearest neighbor search |
| Image Processing | OpenCV 4.11 + Pillow | Image decoding, color space conversion |
| Web Framework | Flask 3.1 | Backend server and routing |
| Frontend | Bootstrap 5 + JavaScript | UI, webcam capture via Canvas API |
| Data Processing | Pandas + NumPy | Attendance CSV handling and numerical ops |

---

## Setup & Installation

### Prerequisites

- Python 3.9+
- Qdrant server (optional — system falls back to file-based search)

### Install Qdrant (Docker)

```bash
docker pull qdrant/qdrant
docker run -p 6333:6333 qdrant/qdrant
```

### Install Dependencies

```bash
git clone https://github.com/junaid-dev-sys/face-recognition-attendance-management-system.git
cd attendance_management
pip install -r requirements.txt
```

### Run

```bash
python app.py
```

The application will be available at `http://localhost:5000`.

> **Note:** On first run, PyTorch will automatically download the pretrained MTCNN and InceptionResnetV1 (VGGFace2) weights. This is a one-time download.

---

## Usage

1. **Register** — Navigate to the registration page, provide a user ID and name, and upload a clear face photo (or use the webcam). The system extracts the face, computes a 512-D embedding, and stores it in the vector database.

2. **Mark Attendance** — Go to the attendance page and capture a face via webcam or image upload. The system runs the full detection-embedding-search pipeline and logs attendance if a match is found.

3. **View Reports** — Generate attendance reports filtered by date range, with per-day breakdowns and summary statistics.
