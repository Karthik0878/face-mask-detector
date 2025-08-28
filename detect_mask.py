import argparse, json, pathlib, sys
import numpy as np
import cv2
import tensorflow as tf

def load_model():
    model_path = pathlib.Path('model/mask_model.h5')
    labels_path = pathlib.Path('model/labels.json')
    if not model_path.exists() or not labels_path.exists():
        print("Model files not found. Train first via: python train_model.py")
        sys.exit(1)

    # Load model
    model = tf.keras.models.load_model(model_path)

    # Load labels safely
    raw_labels = json.loads(labels_path.read_text(encoding='utf-8'))
    if isinstance(raw_labels, dict):
        # Convert dict with string keys -> list ordered by key
        labels = [raw_labels[str(i)] for i in sorted(map(int, raw_labels.keys()))]
    else:
        labels = raw_labels  # already a list

    return model, labels


def predict_frame(model, frame, img_size=160):
    # classify whole frame for simplicity
    img = cv2.resize(frame, (img_size, img_size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
    pred = model.predict(np.expand_dims(img, 0), verbose=0)[0]
    idx = int(np.argmax(pred))
    conf = float(pred[idx])
    return idx, conf

def webcam_loop(model, labels):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return
    try:
        while True:
            ok, frame = cap.read()
            if not ok: 
                break
            idx, conf = predict_frame(model, frame)
            text = f"{labels[idx]} ({conf*100:.1f}%)"
            cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0,255,0) if labels[idx]=='mask' else (0,0,255), 2)
            cv2.imshow("Mask Detector", frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

def run_image(model, labels, path):
    frame = cv2.imread(path)
    if frame is None:
        print(f"Could not read image: {path}")
        return
    idx, conf = predict_frame(model, frame)
    text = f"{labels[idx]} ({conf*100:.1f}%)"
    cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0,255,0) if labels[idx]=='mask' else (0,0,255), 2)
    cv2.imwrite("prediction.jpg", frame)
    print("Saved prediction to prediction.jpg with label:", text)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--webcam', action='store_true')
    ap.add_argument('--image', type=str, help='path to image')
    args = ap.parse_args()
    model, labels = load_model()

    if args.webcam:
        webcam_loop(model, labels)
    elif args.image:
        run_image(model, labels, args.image)
    else:
        print("Use --webcam or --image <path>")

if __name__ == '__main__':
    main()
