
# Face Mask Detector (TensorFlow + OpenCV)

Simple and interview-ready project that trains a CNN (MobileNetV2 transfer learning) to classify **mask** vs **no_mask**, then runs a quick inference on webcam or images.

## Project Structure
```
face-mask-detector/
├─ data/
│  ├─ train/
│  │  ├─ mask/ ... images
│  │  └─ no_mask/ ... images
│  └─ val/
│     ├─ mask/
│     └─ no_mask/
├─ train_model.py
├─ detect_mask.py
├─ requirements.txt
└─ README.md
```

> Tip: If you don't have a dataset, add 30–50 images per class to get a demo working. You can extend later.

## Setup
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

## Train
```bash
python train_model.py --epochs 5 --batch 16 --img 160
```
This will save: `model/mask_model.h5` and `model/labels.json`

## Run (Webcam) 
```bash
python detect_mask.py --webcam
```
Or on an image:
```bash
python detect_mask.py --image sample.jpg
```

## Notes
- Uses **MobileNetV2** as a frozen base with a small head for fast training.
- For simplicity, the webcam script classifies the **whole frame**. For better results, add face detection and crop faces.
- Add screenshots of training curves and webcam output to strengthen your README.
