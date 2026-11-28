# Real-Time Object Detection Using YOLO11

A real-time object detection project built with **Python, YOLO11, and OpenCV**. The application uses a webcam to detect objects, draw bounding boxes, display object names and confidence scores, and show tracking IDs.

## Overview

This project demonstrates real-time computer vision using the YOLO11 Nano (`yolo11n.pt`) pretrained model.

It captures video from a webcam and processes each frame using the YOLO model to identify objects. Detected objects are displayed with bounding boxes and labels in a live video window.

## Features

- Real-time object detection using a webcam
- YOLO11 Nano pretrained model
- Object classification and identification
- Bounding box visualization
- Confidence score display
- Object tracking IDs
- Live video processing using OpenCV
- Simple keyboard control to stop detection

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLO11 | Object detection and tracking |
| Ultralytics | YOLO model framework |
| OpenCV | Webcam access and image processing |
| PyTorch | Deep learning framework |

## Project Structure

```text
object_detection/
│
├── models/
│   └── yolo11n.pt
│
├── webcam_yolo.py
├── yolo_test.py
├── coco.names
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Hitarth-1/object_detection.git
```

### 2. Navigate to the project directory

```bash
cd object_detection
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## Run the Project

Start the webcam object detection application:

```bash
python webcam_yolo.py
```

The application will:

1. Open the connected webcam.
2. Capture live video frames.
3. Process frames using YOLO11.
4. Identify and track detected objects.
5. Display bounding boxes, object labels, confidence scores, and tracking IDs.

Press **Q** on your keyboard to stop the application.

## Model Information

This project uses the YOLO11 Nano pretrained model:

- **Model:** YOLO11n
- **Weights file:** `models/yolo11n.pt`
- **Model framework:** Ultralytics
- **Dataset:** COCO pretrained model

The Nano model is selected to provide a relatively lightweight detection solution suitable for real-time experimentation.

## Requirements

- Python
- A working webcam
- Windows, Linux, or macOS
- Required Python packages listed in `requirements.txt`

A GPU is not mandatory, but compatible GPU hardware can improve inference performance.

## Current Limitations

- Detection performance depends on hardware capabilities.
- Low lighting and camera quality can affect detection accuracy.
- The project currently uses a pretrained model rather than a custom-trained dataset.
- Webcam access is required for live detection.

## Future Improvements

- Improve real-time detection performance.
- Add support for external video files.
- Develop a graphical user interface.
- Experiment with custom-trained object detection models.
- Improve object tracking stability.

## Author

Hitarth Patel

GitHub:(https://github.com/Hitarth-1)

Project Repository:(https://github.com/Hitarth-1/object_detection)

---

If you find this project useful, consider giving the repository a ⭐ on GitHub
