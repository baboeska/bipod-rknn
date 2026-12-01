# Bipod RKNN

Fast AI-powered image sorting, video analysis and live event recording for Rockchip NPU devices.

Bipod RKNN is a collection of lightweight tools designed around RK3588-class hardware and RKNN neural networks. The goal is simple: process large amounts of visual media efficiently using the onboard Rockchip NPU.

Whether you're sorting photo archives, scanning video collections, or monitoring live camera feeds, Bipod RKNN provides a common workflow built around YOLO object detection and tracking.

Built on Linux with NPU kernel support and the Rockchip Toolkit 2.5.0 properly installed.

---

## Applications

### 🖼️ Bipod RKNN Image

Batch image sorting using RKNN object detection.

**File:**

```text
bipod-rknn-images.py
```

**Features**

- Recursive image scanning
- RKNN NPU acceleration
- Automatic object classification
- Folder-based organization
- Tile support for large images
- Handles large photo collections efficiently

**Output Example**

```text
Pictures_Sorted/
├── person/
├── car/
├── dog/
├── cat/
└── empty_or_unknown/
```

Suitable for:

- Photo collections
- Camera trap images
- Drone imagery
- Archive organization

---

### 🎥 Bipod RKNN Video

Offline video event extraction and object tracking.

**File:**

```text
bipod-rknn-video.py
```

**Features**

- RKNN YOLO inference
- Object tracking using ByteTrack
- Snapshot generation
- Event extraction
- CSV reporting
- Recursive video scanning
- Large-scale archive analysis

**Output Example**

```text
Video_Events/
├── events.csv
├── video_summary.csv
├── failures.csv
└── snapshots/
```

Suitable for:

- Wildlife footage
- Security recordings
- Vehicle detection
- Historical video archives

---

### 📹 Bipod RKNN Live

Real-time multi-camera event recorder.

**Files**

```text
bipod-rknn-live.py
bipod-rknn-live-config.yaml
```

**Features**

- Multi-camera support
- RTSP streams
- USB cameras
- MJPEG streams
- RKNN NPU acceleration
- ByteTrack object tracking
- Event recording
- Pre-event buffering
- SQLite event archive
- Automatic storage management
- Camera health monitoring
- Process supervision and auto-recovery

**Output Example**

```text
Bipod_Events/
├── *.mp4
├── bipod-index.sqlite3
├── tracks.csv
└── bipod.log
```

Suitable for:

- Farms
- Workshops
- Warehouses
- Wildlife monitoring
- Remote sites
- Home security

---

## Architecture

```text
Images
   ↓
Bipod RKNN Image

Videos
   ↓
Bipod RKNN Video

RTSP / USB Cameras /MJPEG Cameras
   ↓
Bipod RKNN Live

          ↓

 Rockchip RKNN Runtime
          ↓

      YOLO Models
          ↓

   Rockchip NPU
```

---

## Requirements

### Recommended Hardware

- RK3588
- RK3588S
- Any Rockchip with an onboard NPU accessible in Rockchip Linux Kernel
- #Note: Included *.rknn nets built for RK3568B specifically, please follow Rockchip's guide for using 2.3.2 to make your own for your own hardware.

Examples:

- Orange Pi 5
- Orange Pi 5 Plus
- Rock 5B
- NanoPi R6S
- Radxa CM5

### Operating System

- Armbian
- Debian
- Ubuntu
- Other Linux distributions supporting RKNN Toolkit Lite

### Python Requirements

```bash
pip install opencv-python
pip install numpy
pip install tqdm
pip install supervision
pip install av
pip install pyyaml
pip install rknn-toolkit-lite2
```

---

## Supported Models

Examples:

```text
yolo11n.rknn
yolo11s.rknn
yolo11m.rknn
```

Rockchip Model Zoo exports are recommended.

Other RKNN YOLO exports may work if their output format is compatible with the included decoders.

---

## Quick Start

### Sort Images

```bash
python bipod-rknn-images.py \
    -i ~/Pictures \
    -o ~/Pictures_Sorted
```

### Scan Videos

```bash
python bipod-rknn-video.py \
    -i ~/Videos \
    -o ~/Video_Events
```

### Start Live Recording

```bash
python bipod-rknn-live.py \
    -c bipod-rknn-live-config.yaml
```

---

## Project Status

Current focus areas:

- Reliability and unattended operation

The project is actively evolving and intended to provide practical AI-powered media analysis on affordable Rockchip hardware.

---

## Credits

Bipod RKNN was developed as a practical edge-AI toolkit for Rockchip devices.

Special thanks to:

- Rockchip
- Ultralytics
- Supervision
- ByteTrack
- OpenCV
- FFmpeg/PyAV
- The RKNN community
- Deepseek
- ChatGPT
- Gemini
- Gemma4
- Google Search AI
- Copilot

---

## Disclaimer

This software is provided as-is without warranty.

Users are responsible for complying with all local laws, regulations, privacy requirements and surveillance legislation applicable in their jurisdiction.
