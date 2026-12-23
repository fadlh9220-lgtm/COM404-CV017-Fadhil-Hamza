"""Quick demonstration with already-trained artifacts instead of retraining."""
import argparse
from pathlib import Path
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from classify import descriptor, image_array, LABELS, SIDE
import numpy as np
import joblib
from tensorflow import keras

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", default="imagenet")
    args = parser.parse_args()
    rgb = image_array(args.image)
    svm = joblib.load("results/svm.joblib")
    svm_class = LABELS[int(svm.predict(descriptor(rgb)[None])[0])]
    base = keras.applications.MobileNetV2(input_shape=(SIDE,SIDE,3),
                                         include_top=False, weights=args.weights)
    cut = base.get_layer("block_14_add").output
    trunk, tail = keras.Model(base.input,cut), keras.Model(cut,base.output)
    inp = keras.Input(shape=trunk.output_shape[1:])
    z = tail(inp, training=False)
    z = keras.layers.GlobalAveragePooling2D()(z)
    z = keras.layers.Dropout(0.2)(z)
    out = keras.layers.Dense(6, activation="softmax")(z)
    model = keras.Model(inp, out)
    model.load_weights("results/mobilenet_tail.weights.h5")
    x = keras.applications.mobilenet_v2.preprocess_input(rgb[None].astype(np.float32))
    prob = model(trunk(x, training=False), training=False).numpy()[0]
    print("HSV/LBP SVM:", svm_class)
    print("MobileNetV2:", LABELS[int(np.argmax(prob))], f"({float(max(prob)):.1%} softmax score)")

if __name__ == "__main__":
    main()
