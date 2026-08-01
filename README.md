<div align="center">
  <h1>Scooby-Doo Character Detection & Recognition</h1>
  <p><strong>A robust computer vision system for identifying Scooby-Doo characters in images.</strong></p>

  <!-- Badges -->
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python Version"></a>
  <a href="https://opencv.org/"><img src="https://img.shields.io/badge/OpenCV-4.5+-green.svg" alt="OpenCV"></a>
  <a href="https://scikit-learn.org/"><img src="https://img.shields.io/badge/scikit--learn-0.24+-orange.svg" alt="Scikit-Learn"></a>
  <a href="https://github.com/ultralytics/ultralytics"><img src="https://img.shields.io/badge/YOLO-Ultralytics-yellow.svg" alt="YOLO"></a>
</div>

## 📌 Overview

This project implements a complete Computer Vision pipeline designed to detect and recognize characters from the animated series *Scooby-Doo*. It addresses two main tasks:

1. **Face Detection (Task 1):** Accurately detect all faces present in the given images.
2. **Character Recognition (Task 2):** Classify the detected faces into one of the four main characters: **Fred, Daphne, Shaggy, and Velma**.

## ✨ Features

- **Multi-Scale Detection:** Utilizes a sliding window approach with image pyramids to detect faces of varying sizes.
- **Robust Feature Extraction:** Leverages Histogram of Oriented Gradients (HOG) to capture shape and texture information.
- **SVM Classification:** Employs Support Vector Machines (SVM) for reliable binary and multi-class classification.
- **Non-Maximum Suppression (NMS):** Effectively reduces overlapping bounding boxes to keep only the most confident detections.
- **YOLOv8 Integration:** Includes an advanced YOLO-based solution for state-of-the-art detection accuracy (Bonus Implementation).
- **Comprehensive Evaluation Tools:** Built-in scripts to visualize detections, debug bounding boxes, and evaluate model performance.

## 🛠️ Tech Stack

- **Core Language:** Python 3.8+
- **Computer Vision:** OpenCV, scikit-image
- **Machine Learning:** scikit-learn, Ultralytics (YOLO)
- **Data Manipulation & Visualization:** NumPy, Matplotlib, Pillow

## 🏗️ Architecture

The classic detection pipeline operates through the following stages:

1. **Sliding Window + Image Pyramid:** The input image is scaled down successively. At each scale, a fixed-size window slides across the image to extract patches.
2. **HOG Feature Extraction:** For every patch, HOG features are computed to generate a robust descriptor.
3. **SVM Classifier:** The extracted features are passed through a trained Linear SVM. First, a face/non-face classifier identifies potential faces. Then, a character-specific classifier identifies the character.
4. **Non-Maximum Suppression:** Redundant, overlapping detections for the same face are merged or suppressed based on Intersection over Union (IoU) and confidence scores.

## 🚀 Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/CavaTema2.git
   cd CavaTema2
   ```

2. **Install the dependencies:**
   It is recommended to use a virtual environment.
   ```bash
   pip install -r requirements.txt
   ```

## 🎮 Usage

### Full Pipeline Execution
To run the complete pipeline (training + inference):
```bash
python RunProject.py
```

### Custom Input/Output Directories
Specify custom directories for testing:
```bash
python RunProject.py --input path/to/images --output path/to/output
```

### Visualizing Detections
To see the model in action on a single image:
```bash
python visualize_detections.py --image path/to/image.jpg
```
*(Alternatively, use `src/run_project.py --visualize path/to/image.jpg` depending on your setup).*

## 📂 Project Structure

```
CavaTema2/
│
├── src/                      # Source code for the core pipeline
│   ├── config.py             # Hyperparameters (Window size, HOG params, SVM C)
│   ├── data_loader.py        # Dataset parsing and pre-processing
│   ├── feature_extraction.py # HOG descriptors implementation
│   ├── classifier.py         # SVM training and prediction logic
│   ├── sliding_window.py     # Multi-scale patch extraction
│   ├── nms.py                # Non-Maximum Suppression algorithm
│   └── run_project.py        # Main pipeline orchestrator
│
├── yolo/                     # YOLO-based bonus implementation
├── *.pkl                     # Pre-trained SVM models (e.g., face_detector.pkl)
├── RunProject.py             # Entry point script
├── requirements.txt          # Python dependencies
└── ...                       # Various debugging and validation scripts
```

## ⚙️ Configuration

You can easily tweak the system's performance by modifying parameters in `src/config.py`:
- `WINDOW_SIZE`: The base patch size for sliding windows (default: 64x64)
- `HOG_ORIENTATIONS`, `HOG_PIXELS_PER_CELL`: Feature extraction granularity
- `SCALE_FACTOR`: Step size for the image pyramid (default: 1.2)
- `NMS_THRESHOLD`: Strictness of duplicate removal (default: 0.3)
- `SVM_C`: Regularization parameter for the classifiers

## 🎓 Academic Context

This project was developed for the **Computer Vision (CAVA)** course (2025). It demonstrates the practical application of both classical machine learning techniques and modern deep learning architectures in solving real-world computer vision tasks.
