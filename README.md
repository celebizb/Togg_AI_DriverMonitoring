[README (1).md](https://github.com/user-attachments/files/29407170/README.1.md)
# Togg_AI_DriverMonitoring
Project for Teknofest 5G and road safety competition. Team FIRTINA TŞEBGM KTÜ UZAY NBX 
# TOGG AI — Driver Behavior Monitoring & Road Safety System

A real-time, single-pipeline computer-vision system that monitors driver behavior and extracts vehicle information from in-cabin and roadside video. It detects phone use, smoking, drowsiness, seatbelt violations, yawning, and looking-away — while simultaneously reading vehicle type, color, and license plate.

Built for the **TEKNOFEST 5G & AI Smart Road Safety Competition** by team **FIRTINA TŞEBGM KTÜ UZAY NBX**.


---

## Table of Contents
- [What It Does](#what-it-does)
- [Why It's Different](#why-its-different)
- [System Architecture](#system-architecture)
- [Engineering Highlights](#engineering-highlights)
- [Results](#results)
- [Datasets](#datasets)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation & Usage](#installation--usage)
- [Output Format](#output-format)
- [Future Work](#future-work)

---

## What It Does

The system runs a video stream through one integrated inference pipeline and produces structured, frame-timestamped detections:

| Capability | Method |
|---|---|
| **License plate detection & OCR** | YOLOv8 detector → 5-stage hybrid OCR pipeline (Turkish plates) |
| **Drowsiness / fatigue** | MediaPipe Face Mesh, Eye Aspect Ratio (EAR) |
| **Phone use** | YOLOv8 object detection + skeleton-geometry heuristics |
| **Smoking** | ROI-cropped YOLOv8 detection + hand-to-mouth heuristic |
| **Pose / skeleton** | YOLOv8s-Pose, 17-point COCO keypoints |
| **Seatbelt violation, yawning, looking-away** | Driver-action detection |
| **Vehicle type** | Custom TOGG (T10X SUV / T10F Sedan) + generic classes |
| **In-cabin laptop** | Transfer learning from COCO (class isolation) |
| **Night vision** | CLAHE adaptive contrast enhancement |

Each detected event is fused into an overall driver state — **Normal → Warning → Danger** — and written to a standardized JSON output.

---

## Why It's Different

Most driver-monitoring demos run every model independently over the full video frame. That approach produces constant cross-talk and false alarms (a phone on the back seat triggers an alert; a blink registers as sleep).

We rebuilt the system around a **cascade (staged) architecture** with a single central controller. The frame is processed once, the driver is isolated, and every downstream model runs only on the cropped driver region. This eliminated background noise, cut false positives, and made the whole system fast enough to run in real time on commodity hardware.

The most distinctive idea is **skeleton-informed inference**: when an object (phone, cigarette) is hidden in the driver's hand or lost in the dark, we infer the action from human-body geometry instead of from the object itself.

---

## System Architecture

### Before — scattered, independent models
```
Video Frame (full)
   ├──► phone_detection.py   → scans whole frame
   ├──► smoking.py           → scans whole frame
   ├──► distraction.py       → scans whole frame
   ├──► drowsiness_mp.py     → scans whole frame
   └──► detection.py         → scans whole frame
Problem: models conflict with each other and with irrelevant
objects; back-seat phones trigger false alarms.
```

### After — cascade pipeline with a single "brain"
```
Video Frame (full)
   │
   ├──► PlateDetector  → license plate only (independent stage)
   │
   └──► DriverMonitor  (central controller)
           │
           ├─ 1. YOLOv8s-Pose → person detection + 17-point skeleton
           │
           ├─ 2. ROI crop → keep only the driver region (+15% padding)
           │        ├─ CLAHE          → night / low-light enhancement
           │        ├─ phone_model    → run on ROI only
           │        └─ smoking_model  → run on ROI only
           │
           ├─ 3. MediaPipe Face Mesh → eye/face fatigue analysis
           │
           └─ 4. Heuristics → skeleton geometry for occluded objects
```

### Decision fusion (`distracted_level`)
```
phone_detected      → Danger   🔴
drowsiness alert     → Danger   🔴
smoking_detected     → Warning  🟡
drowsy               → Warning  🟡
none of the above    → Normal   🟢
```

---

## Engineering Highlights

### 1. Skeleton-Informed Occlusion Handling
Traditional detectors fail when the target is hidden by the hand or lost in darkness. We solved this with kinematic reasoning over the 17-point COCO skeleton from YOLOv8s-Pose.

- **Shoulder-width normalization.** Raw pixel distances are meaningless across camera distances, so we compute `ref_dist = distance(left_shoulder, right_shoulder)` per frame and scale every threshold to it. This makes detection **resolution- and distance-independent**.
  - Phone (ear) threshold = `ref_dist × 0.40`
  - Smoking (mouth) threshold = `ref_dist × 0.25`
- **Hidden-phone detection.** If a wrist stays within the ear threshold for **5 consecutive frames (~0.2 s)**, the system raises a `phone (skeleton)` event — *even when the phone itself is never seen* — and draws a virtual box around the wrist.
- **Hidden-smoking detection.** A hand-near-mouth signal **boosts cigarette confidence by +30%** as a *reinforcing* cue. It deliberately does **not** fire on its own, to avoid the high false-positive rate that an independent skeleton-only smoking alarm would create.

### 2. Five-Stage Hybrid License-Plate OCR
Instead of trusting a single monolithic OCR model, plate reading runs through a decoupled multi-stage pipeline (`src/ocr.py`):

1. **Geometric alignment & stretching.** The blue "TR" strip (a frequent OCR trap) is heuristically cropped at 10% of plate width; the remainder is stretched to the natural `472×110` aspect ratio with `cv2.INTER_CUBIC`, plus a 15×20 px padding border so edge characters aren't clipped. This is what prevents the classic `8 → 0 / B` confusion.
2. **Multi-variant preprocessing.** The plate is enhanced in parallel through several variants (Normal, **CLAHE**, **Otsu** threshold, **gamma** correction for headlight glare, Laplacian **sharpening** `[[-1,5,-1]]` for motion blur) and each is run through EasyOCR.
3. **Majority voting + early exit.** Candidate reads are combined by majority vote. To avoid a CPU bottleneck, the loop **breaks as soon as any variant returns a valid-format plate above 0.85 confidence — cutting processing time by ~60%**.
4. **Position-aware correction & format validation.** Turkish characters are mapped to ASCII; a position-sensitive corrector enforces plate grammar (province code must be digits → `O→0`, `I→1`; letter block → `5→S`, `8→B`) and validates against `^([0-9]{2})([A-Z]{1,3})([0-9]{2,4})$`.
5. **Multi-frame memory (PlateTracker).** Successive reads are compared with **Levenshtein edit distance**; reads within distance ≤ 2 are merged as the same plate, and a plate is only committed after being confirmed in **≥ 3 frames** (`vote_threshold=3`). This drives single-frame glare/mud misreads in the final output to **~0%**.

### 3. False-Alarm & Jitter Suppression
- **Driver Lock + cascade cropping.** The largest person in frame is locked as the driver and tracked by IoU; phone/smoking models run only inside that ROI (+15% padding), so back-seat passengers are fully excluded.
- **Exponential smoothing** of bounding boxes (`alpha_center=0.7`, `alpha_size=0.3`) removes per-frame jitter.
- **Dimension Lock** keeps the last reliable box for a 15-frame cooldown when a detection briefly drops, so tracking doesn't flicker.

### 4. Tuned Drowsiness Logic
- EAR threshold tightened from **0.25 → 0.15** (real sleep only, not glances).
- Closed-eye duration raised from **15 → 35 frames (~0.58 s)** — blinks and looking down no longer trigger alarms.
- **Hierarchical control:** when phone use is detected, drowsiness alerts are suppressed, cleanly separating *distraction* from *fatigue*.
- A short **start-up warm-up** prevents bogus sleep alarms before the system has baseline data.

### 5. Performance Optimizations
- **Model selection by hardware budget.** Benchmarked YOLOv8n-Pose (82.1% mAP, too weak), YOLOv8m-Pose (90% mAP but < 6 FPS on the eval CPU), and chose **YOLOv8s-Pose (87.7% mAP, ~12 FPS CPU)** for the best speed/accuracy trade-off.
- **FP16 half-precision** (`half=True`) doubled inference speed with no measurable accuracy loss.
- **Automatic 4K → 1280 px downscaling** prevents CPU collapse on high-resolution input without hurting model quality.
- **Class isolation** for laptop detection: the COCO-pretrained YOLO is constrained to `classes=[63]` so it never wastes compute scanning the other 79 classes.

### 6. Transfer Learning, Done by the Rules
In-cabin laptop detection reuses the open-source COCO-pretrained YOLOv8 (`Laptop`, class 63) via transfer learning — explicitly permitted under the competition's open-dataset rule — instead of collecting redundant data from scratch.

---

## Results

Final metrics on held-out test subsets the models never saw during training:

| Class / Model | mAP@50 | Precision | Recall | F1 |
|---|---|---|---|---|
| TOGG Vehicle | **0.978** | 0.965 | 0.967 | 0.970 |
| Driver Distraction | 0.974 | 0.949 | 0.953 | 0.950 |
| Phone | 0.972 | 0.967 | 0.964 | 0.970 |
| Teknocan | 0.893 | 0.907 | 0.893 | 0.880 |
| Smoking | 0.884 | 0.924 | 0.795 | 0.860 |
| License Plate | 0.760 | 0.830 | 0.732 | 0.780 |

- **Real-time throughput:** ~30 FPS on an NVIDIA RTX 4060; ~12 FPS on CPU.
- The lower plate mAP is expected and honest: unlike fixed-distance cabin targets, plates are a **dynamic outdoor target at 5–25 m**, subject to motion blur and glare. The OCR pipeline above is what recovers real-world accuracy on top of that detector.
- `val_box_loss` curves decline steadily for every model, indicating genuine generalization rather than memorization.

---

## Datasets

A **hybrid strategy** was used: competition-specific classes were collected and **manually labeled in Roboflow** by the team; visually complex classes leveraged curated open-source data. All sets were class-balanced by design.

| Dataset | Raw | Final (after aug) | Source |
|---|---|---|---|
| Driver Distraction | 4,101 | 9,843 | Open source |
| Phone | 1,889 | 4,533 | Open source |
| TOGG Vehicle | 1,673 | 4,017 | **Custom** |
| Smoking | 1,731 | 3,771 | **Custom** |
| License Plate | 1,115 | 3,458 | **Custom** |
| Teknocan | 140 | 336 | **Custom** |

**Data discipline:**
- Standard **70 / 20 / 10** train/val/test split.
- **Augmentation applied to the training set only** — validation and test sets are exempt to prevent data leakage and overfitting.
- Preprocessing: Auto-Orient, 640×640 resize, contrast adjustment.
- Augmentation: horizontal flip, ±10–15° rotation, brightness/saturation shifts, blur, pixel noise.
- **Deliberate imbalance:** complex tasks (driver actions) get thousands of images; distinctive targets (Teknocan) need only hundreds — avoiding bloated data keeps on-vehicle FPS high.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language / Env | Python 3.10, Conda |
| Detection | Ultralytics YOLOv8 / YOLOv8s-Pose (PyTorch) |
| Face / Fatigue | MediaPipe Face Mesh (EAR) |
| OCR | EasyOCR (CRNN) + custom hybrid pipeline |
| Vision ops | OpenCV, NumPy |
| Inference optimization | FP16 half-precision, class isolation, ROI cascade |
| Dataset tooling | Roboflow, TRDG (synthetic plates) |
| Deployment | Docker (CUDA 12.1, NVIDIA Tesla T4) |

---

## Project Structure

```
togg_ai_project/
├── main.py              ← Entry point (batch video)
├── main_live.py         ← Live camera mode
├── src/
│   ├── detection.py     ← PlateDetector + DriverMonitor (cascade brain)
│   ├── ocr.py           ← EasyOCR-based 5-stage plate pipeline
│   ├── drowsiness_mp.py ← MediaPipe fatigue detection
│   ├── video_processor.py
│   └── utils.py
├── models/
│   ├── plate/  phone/  smoking/  pose/   ← trained weights
├── data/                ← training datasets
├── assets/              ← test media
├── outputs/  logs/  tests/  scripts/  docs/
```

---

## Installation & Usage

```bash
# Environment
conda create -n togg_ai python=3.10
conda activate togg_ai
pip install -r requirements.txt
```

```bash
# Process a video file
python main.py --input assets/videos/video_2.mp4 --output outputs/videos/result.mp4

# With GPU
python main.py --input assets/videos/video_2.mp4 --output outputs/videos/result.mp4 --gpu

# Live camera
python main_live.py
```

### Docker (competition evaluation target)
Built on `nvidia/cuda:12.1.0-base-ubuntu22.04`, evaluated on an NVIDIA Tesla T4.

```bash
docker build -t togg_ai:latest .
docker run --rm --gpus all \
  -v <video>:/app/data/input/video.mp4 \
  -v <run-dir>:/app/data/output \
  togg_ai:latest
```

---

## Output Format

Results are written to `/app/data/output/results.json` with ASCII-safe, lowercase labels:

```json
{
  "video_id": "video_001.mp4",
  "arac_bilgisi": {
    "tip": "sedan",
    "plaka": "34ABC123",
    "renk": "beyaz",
    "confidence_score": 0.94
  },
  "tespitler": [
    { "zaman_saniye": 14.5, "kategori": "sofor_eylemi", "etiket": "telefonla_konusma", "confidence_score": 0.89 },
    { "zaman_saniye": 22.1, "kategori": "nesneler",     "etiket": "teknocan",          "confidence_score": 0.95 }
  ]
}
```

---

## Future Work

- **Fully in-house OCR.** An R&D pipeline using **TRDG** has already been built to generate synthetic Turkish plates across all 81 provinces, weighted by TÜİK registration statistics (with tilt, smudge, fade, and scratch effects) to counter province bias. The next version (v3.0) will train a **custom CRNN reader from scratch** on this data, removing the EasyOCR dependency entirely.
- **5G Open Gateway integration.** The broader system design pairs the AI core with a Flutter/FastAPI app that uses Number Verification (silent auth) and Quality-on-Demand APIs to dynamically prioritize network bandwidth during high-risk moments.

---

<sub>Developed for the TEKNOFEST 5G & AI Smart Road Safety Competition · Karadeniz Technical University</sub>
