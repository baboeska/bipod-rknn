<img width="832" height="448" alt="bipodlogo" src="https://github.com/user-attachments/assets/038977c6-1981-484d-b5cf-ab12c7491c68" />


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
- <img width="1353" height="441" alt="picturefolders" src="https://github.com/user-attachments/assets/5cb757bd-6787-4b6f-9a8e-4002acbe6b9b" />
- Tile support for large images
- <img width="1536" height="1024" alt="tilingvsresize" src="https://github.com/user-attachments/assets/1206905b-26ab-4950-9f41-7fe79f247314" />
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
- <img width="700" height="280" alt="snapshots" src="https://github.com/user-attachments/assets/a4233c11-7fe5-4d9d-b6f0-e5d068f3c85a" />
- Event extraction
- CSV reporting
- <img width="1343" height="153" alt="logs" src="https://github.com/user-attachments/assets/dfc781fd-3aea-41f2-a215-a583cc1c9652" />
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
- <img width="1380" height="550" alt="cameravideos" src="https://github.com/user-attachments/assets/ac2d1ea7-c62d-47d2-96e4-67b821775eb7" />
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
