# 🏏 WicketTracker
### AI-Powered Cricket Wicket Detection & Pitching Analysis System

WicketTracker is an AI-powered cricket video analysis system designed to automatically identify wicket-taking deliveries from full-match cricket broadcasts and perform detailed ball and pitch analysis.

The system combines **Scoreboard OCR, YOLO-based Object Detection, Ball Tracking, Trajectory Analysis, Pitching Point Estimation, Line & Length Classification, and Heatmap Generation** to transform cricket broadcast videos into meaningful cricket analytics.

---

## 🎯 Project Overview

WicketTracker aims to automate the analysis of wicket-taking deliveries using computer vision and artificial intelligence.

It supports two analysis modes:

- **Full Match Analysis:** Processes a complete cricket match, identifies wicket events using scoreboard OCR, and extracts the corresponding delivery clips.
- **Individual Clip Analysis:** Processes uploaded wicket delivery clips directly without requiring full-match OCR.

The extracted or uploaded clips are passed through the pitch and ball analysis pipeline to estimate pitching positions, classify deliveries, and generate visual analytics.

---

## ⚙️ Complete System Workflow

```text
                    VIDEO INPUT
                         |
              +----------+----------+
              |                     |
         FULL MATCH            INDIVIDUAL CLIPS
              |                     |
         Scoreboard OCR        Video Validation
              |
         Wicket Detection
              |
       Match Chronology
              |
       DRS / Replay Validation
              |
       Delivery Localization
              |
       Wicket Clip Extraction
              |
              +----------+
                         |
                  VERIFIED CLIPS
                         |
              +----------+----------+
              |                     |
         PITCH DETECTOR         BALL DETECTOR
              |                     |
         Pitch Region           Ball Detection
              |                     |
         Pitch Geometry         Ball Tracking
              |                     |
         Coordinate Mapping     Trajectory Analysis
              |                     |
              +----------+----------+
                         |
                PITCHING POINT
                   ESTIMATION
                         |
              LINE & LENGTH
                 CLASSIFICATION
                         |
                PITCH ANALYTICS
                         |
              +----------+----------+
              |          |         |
           Heatmaps    Pitch Maps  Matrix
              |          |         |
              +----------+----------+
                         |
                 ANALYSIS REPORT
                         |
                 RESULTS DASHBOARD
```

---

## 🧠 Main Modules

### 1. Scoreboard OCR – Wicket Event Detection

The OCR module analyzes full-match cricket videos and extracts scoreboard information to identify potential wicket events.

**Main responsibilities:**
- Full-match video processing and frame sampling.
- Scoreboard region extraction.
- Image preprocessing and enhancement.
- Scoreboard text recognition using OCR.
- Runs, wickets, overs and team information parsing.
- Scoreboard tracking and temporal validation.
- Wicket-count change detection.
- Match chronology and innings tracking.
- DRS and replay handling.
- Delivery localization and wicket clip extraction.
- Clip validation and event metadata generation.

**Output:** Extracted wicket delivery clips and structured event information.

### 2. Pitch Detector

The pitch detection module identifies the cricket pitch region within broadcast video frames.

**Main responsibilities:**
- Cricket pitch region detection.
- YOLO-based pitch object detection.
- Pitch bounding-box extraction.
- Pitch geometry estimation.
- Pitch reference stabilization.
- Pitch coordinate calibration.
- Perspective transformation for top-down pitch representation.

**Output:** Detected pitch region and pitch geometry information.

### 3. Ball Detector

The ball detection module identifies the cricket ball in video frames.

**Main responsibilities:**
- Frame-by-frame ball detection.
- YOLO-based object detection.
- Ball bounding-box extraction.
- Confidence-based detection filtering.
- Pitch-region filtering.
- Ball coordinate extraction.

**Output:** Ball detections with frame coordinates and confidence values.

### 4. Ball Tracking & Trajectory Analysis

The tracking module connects ball detections across consecutive frames to reconstruct the ball's movement.

**Main responsibilities:**
- Ball detection association.
- Frame-by-frame coordinate tracking.
- Tracking-chain construction.
- Camera movement and cut handling.
- Missing detection handling.
- Trajectory reconstruction.
- Bounce and pitching-point estimation.

**Output:** Ball movement coordinates and estimated pitching locations.

### 5. Pitching Point & Line-Length Classification

This module analyzes the estimated pitching point and classifies the delivery.

**Main responsibilities:**
- Pitching-point estimation.
- Perspective-aware coordinate mapping.
- Distance calculation.
- Lateral position estimation.
- Line classification.
- Length classification.
- Line-and-length matrix generation.

**Output:** Pitching coordinates, delivery line and length categories.

### 6. Heatmap & Analytics Generation

The analytics module combines delivery information to generate visual representations of bowling patterns.

**Generated analytics include:**
- Pitching-point heatmaps.
- Top-down pitch maps.
- Line-and-length matrix heatmaps.
- Broadcast pitch visualizations.
- Delivery statistics.
- Coaching analytics reports.

**Output:** Visual analytics and downloadable reports.

---

## ☁️ Cloud Processing Architecture

WicketTracker is designed to support cloud-based video processing to reduce the storage and computational requirements on users' local computers.

The planned cloud workflow uses:

- **Google Drive:** Cloud storage for input videos, project files and generated results.
- **Google Colab:** Cloud execution environment for video processing and GPU inference when available.
- **GPU Acceleration:** Speeds up supported OCR and object-detection workloads.
- **Temporary Processing Storage:** Stores intermediate frames, clips and processing data.
- **Cloud Output Storage:** Stores generated heatmaps, analytics and reports.

### Cloud Workflow

```text
User Upload
    |
Google Drive
    |
Google Colab Runtime
    |
Load Project & Models
    |
GPU-Accelerated Processing
    |
OCR / Pitch / Ball Analysis
    |
Generate Analytics
    |
Save Final Results
    |
Temporary File Cleanup
```

---

## 📊 Analysis Outputs

WicketTracker is designed to generate:

| Output | Description |
|---|---|
| Wicket Clips | Extracted wicket-taking deliveries |
| Event Metadata | Wicket events and match information |
| Ball Coordinates | Frame-by-frame detected ball positions |
| Trajectory | Reconstructed ball movement |
| Pitching Points | Estimated ball landing positions |
| Length Classification | Delivery length categories |
| Line Classification | Delivery line categories |
| Pitch Heatmaps | Visual representation of pitching distribution |
| Top-Down Pitch Maps | Pitching locations in normalized pitch coordinates |
| Line-Length Matrix | Distribution across delivery categories |
| HTML Report | Combined cricket analytics report |

---

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | React, Vite |
| Backend | Python |
| Computer Vision | OpenCV |
| OCR | EasyOCR |
| Object Detection | YOLO |
| Ball Tracking | Computer Vision Tracking Algorithms |
| Numerical Processing | NumPy |
| Visualization | Matplotlib / OpenCV |
| Cloud Processing | Google Colab |
| Cloud Storage | Google Drive |

---

## 👥 Team Responsibilities

| Team Member | Responsibility |
|---|---|
| Person 1 | Scoreboard OCR & Ball Detection |
| Person 2 | Pitch Detection |
| Person 3 | Ball Tracking & Heatmap Generation |
| Person 4 | Frontend Development |
| Person 5 | Backend Integration |

---

## 🚀 Project Objectives

- Automate wicket-event identification from full-match cricket videos.
- Extract relevant wicket-taking delivery clips.
- Detect cricket pitch regions and cricket balls.
- Reconstruct ball movement and estimate pitching points.
- Classify bowling deliveries based on line and length.
- Generate interactive and visual cricket analytics.
- Reduce local hardware requirements through cloud processing.

---

## 📌 Project Status

**Status: Under Development**

WicketTracker is being developed as a modular cricket video analysis platform. Its OCR, object detection, tracking and analytics components are being integrated into a unified application.

Future development focuses on improving detection accuracy, handling different broadcast camera angles, optimizing long-video processing and completing cloud deployment.

---

## 📚 Documentation

Detailed technical documentation, architecture diagrams, module descriptions and workflow diagrams are available in the `docs/` directory.

---

## 🏏 WicketTracker

**Turning Cricket Broadcast Videos into Intelligent Cricket Analytics.**
