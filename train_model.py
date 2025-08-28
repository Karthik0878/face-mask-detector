
import os, json, argparse, pathlib
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image_dataset_from_directory

def build_model(img_size=160, num_classes=2):
    base = MobileNetV2(input_shape=(img_size, img_size, 3), include_top=False, weights='imagenet')
    base.trainable = False
    inputs = tf.keras.Input(shape=(img_size, img_size, 3))
    x = preprocess_input(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data', help='data root with train/ and val/')
    ap.add_argument('--img', type=int, default=160, help='image size')
    ap.add_argument('--batch', type=int, default=16, help='batch size')
    ap.add_argument('--epochs', type=int, default=5, help='epochs')
    args = ap.parse_args()

    data_root = pathlib.Path(args.data)
    train_dir = data_root / 'train'
    val_dir = data_root / 'val'
    assert train_dir.exists() and val_dir.exists(), f"Expected {train_dir} and {val_dir}"

    train_ds = image_dataset_from_directory(
        train_dir, label_mode='int', image_size=(args.img, args.img), batch_size=args.batch, shuffle=True)
    val_ds = image_dataset_from_directory(
        val_dir, label_mode='int', image_size=(args.img, args.img), batch_size=args.batch, shuffle=False)

    class_names = train_ds.class_names
    model = build_model(args.img, num_classes=len(class_names))

    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs)

    out_dir = pathlib.Path('model')
    out_dir.mkdir(exist_ok=True)
    model.save(out_dir / 'mask_model.h5')
    with open(out_dir / 'labels.json', 'w', encoding='utf-8') as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    print("Saved model to", out_dir)

if __name__ == '__main__':
    main()
