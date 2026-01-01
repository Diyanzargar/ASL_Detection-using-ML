# ASL Detection

A deep learning project that classifies American Sign Language hand gestures using convolutional neural networks.

## Overview

This project recognizes 29 ASL classes (A-Z, space, delete, nothing) from hand gesture images. It supports both custom CNN training and transfer learning with MobileNetV2.

## Dataset

**Training:** ~87,000 images (3,000 per class)
**Test:** 29 images
**Classes:** 29 (alphabet + special characters)
**Image Size:** 200x200 → resized to 64x64

## Getting Started

```bash
# Setup
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run training (GPU recommended)
python asl_detection.py

# Or use the notebook
jupyter notebook asl_detection.ipynb
```

## Models

**Custom CNN:** 4-block architecture with batch normalization and dropout
**Transfer Learning:** MobileNetV2 pretrained on ImageNet (optional)

Set `USE_TRANSFER_LEARNING = True` in the script to use MobileNetV2.

## Project Structure

```
├── asl_detection.py         # Main script
├── asl_detection.ipynb      # Jupyter notebook
├── archive/                 # Dataset folder
│   ├── asl_alphabet_train/
│   └── asl_alphabet_test/
├── requirements.txt         # Dependencies
├── outputs/                 # Generated plots
└── models/                  # Saved models
```

## Features

- Data augmentation (rotation, shifts, zoom)
- Early stopping and learning rate scheduling
- Grad-CAM visualization (requires tf-keras-vis)
- Real-time webcam prediction (requires OpenCV)
- Multiple export formats

## Results

Expected accuracy: 95-99% on validation set. Training takes 15-60 minutes depending on hardware (GPU vs CPU).

## Usage

```python
from asl_detection import predict_from_image, predict_realtime

# Predict from image file
predict_from_image('path/to/hand.jpg')

# Real-time webcam (press 'q' to quit)
predict_realtime()
```
