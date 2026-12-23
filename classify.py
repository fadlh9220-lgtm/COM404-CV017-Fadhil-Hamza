"""CV-017: compare HSV/LBP + SVM against partially fine-tuned MobileNetV2."""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

LABELS = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
SEED = 17
SIDE = 128
OUT = Path("results")


def collect(root):
    """Read only images within the six known classes."""
    items = []
    for idx, label in enumerate(LABELS):
        for path in sorted(root.joinpath(label).glob("*")):
            if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                items.append((path, idx))
    if len(items) != 2527:
        raise ValueError(f"Expected 2527 images, found {len(items)} in {root}")
    return items


def image_array(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((SIDE, SIDE), Image.Resampling.BILINEAR))


def descriptor(rgb):
    """Three normalized HSV histograms and a 256-bin local binary pattern histogram."""
    hsv = np.array(Image.fromarray(rgb).convert("HSV"))
    parts = [np.histogram(hsv[:, :, k], bins=16, range=(0, 256))[0] for k in range(3)]
    g = np.asarray(Image.fromarray(rgb).convert("L"), dtype=np.int16)
    center = g[1:-1, 1:-1]
    lbp = np.zeros_like(center, dtype=np.uint8)
    offsets = [(-1,-1), (-1,0), (-1,1), (0,1), (1,1), (1,0), (1,-1), (0,-1)]
    for bit, (dy, dx) in enumerate(offsets):
        neighbor = g[1+dy:127+dy, 1+dx:127+dx]
        lbp |= ((neighbor >= center).astype(np.uint8) << bit)
    parts.append(np.bincount(lbp.ravel(), minlength=256))
    return np.concatenate([h / max(1, h.sum()) for h in parts]).astype(np.float32)


def augment_small(x, y):
    """Balance only smaller training classes up to the median training count."""
    rng = random.Random(SEED)
    counts = np.bincount(y, minlength=6)
    target = int(np.median(counts))
    extra, labels = [], []
    for k, n in enumerate(counts):
        choices = np.flatnonzero(y == k).tolist()
        for _ in range(max(0, target - n)):
            im = Image.fromarray(x[rng.choice(choices)])
            if rng.random() < 0.5:
                im = ImageOps.mirror(im)
            im = im.rotate(rng.uniform(-18, 18), resample=Image.Resampling.BILINEAR,
                           fillcolor=(235, 235, 235))
            im = ImageEnhance.Brightness(im).enhance(rng.uniform(.85, 1.15))
            extra.append(np.asarray(im))
            labels.append(k)
    if not extra:
        return x, y
    return np.concatenate((x, np.asarray(extra))), np.concatenate((y, labels))


def train_svm(x_train, y_train, x_val, y_val, x_test):
    a, b, c = [np.stack([descriptor(im) for im in x])
               for x in (x_train, x_val, x_test)]
    best, best_score, best_c = None, -1, None
    for penalty in (0.5, 2, 8, 32):
        clf = make_pipeline(StandardScaler(), SVC(C=penalty, gamma="scale", class_weight="balanced"))
        clf.fit(a, y_train)
        score = f1_score(y_val, clf.predict(b), average="macro", zero_division=0)
        print(f"SVM C={penalty}: validation macro F1={score:.4f}", flush=True)
        if score > best_score:
            best, best_score, best_c = clf, score, penalty
    import joblib
    joblib.dump(best, OUT / "svm.joblib", compress=3)
    return best.predict(c), best_c, best_score


def train_mobile(x_train, y_train, x_val, y_val, x_test, weights):
    # Restrict CPU pools before loading TensorFlow.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "5")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
    import tensorflow as tf
    from tensorflow import keras
    keras.utils.set_random_seed(SEED)
    base = keras.applications.MobileNetV2(input_shape=(SIDE, SIDE, 3),
                    include_top=False, weights=weights)
    # Freeze the trunk. Cache its activations to make CPU training practical.
    cut = base.get_layer("block_14_add").output
    trunk = keras.Model(base.input, cut)
    trunk.trainable = False
    tail = keras.Model(cut, base.output)

    def cached(images):
        chunks = []
        for start in range(0, len(images), 32):
            batch = keras.applications.mobilenet_v2.preprocess_input(
                        images[start:start + 32].astype(np.float32))
            chunks.append(trunk(batch, training=False).numpy())
        return np.concatenate(chunks)
    a, b, c = [cached(x) for x in (x_train, x_val, x_test)]
    print("Cached frozen trunk features", a.shape, flush=True)

    tail.trainable = False
    inputs = keras.Input(shape=a.shape[1:])
    # training=False ensures pretrained batch-normalization statistics stay fixed.
    h = tail(inputs, training=False)
    h = keras.layers.GlobalAveragePooling2D()(h)
    h = keras.layers.Dropout(0.2)(h)
    outputs = keras.layers.Dense(6, activation="softmax")(h)
    model = keras.Model(inputs, outputs)
    counts = np.bincount(y_train, minlength=6)
    class_weight = {i: float(len(y_train) / (6 * count)) for i, count in enumerate(counts)}

    def batches(x, y, shuffle=False):
        ds = tf.data.Dataset.from_tensor_slices((x, y))
        if shuffle:
            ds = ds.shuffle(len(y), seed=SEED, reshuffle_each_iteration=True)
        opts = tf.data.Options()
        opts.threading.private_threadpool_size = 2
        opts.threading.max_intra_op_parallelism = 1
        return ds.batch(32).with_options(opts).prefetch(1)
    tr, va = batches(a, y_train, True), batches(b, y_val)

    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    warm = model.fit(tr, validation_data=va, epochs=5, verbose=2,
                     class_weight=class_weight)
    tail.trainable = True
    for layer in tail.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(1e-4),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    fine = model.fit(tr, validation_data=va, epochs=10, verbose=2,
                     class_weight=class_weight,
                     callbacks=[keras.callbacks.EarlyStopping(
                         monitor="val_loss", patience=3, restore_best_weights=True)])
    predictions = []
    for start in range(0, len(c), 32):
        predictions.extend(np.argmax(model(c[start:start+32], training=False).numpy(), axis=1))
    history = {"warmup": warm.history, "fine_tune": fine.history}
    # Save just the trained head/tail weights with the known architecture in this script.
    inference_model = keras.models.clone_model(model)
    inference_model.set_weights(model.get_weights())
    inference_model.save_weights(OUT / "mobilenet_tail.weights.h5")
    return np.array(predictions), history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("dataset-resized"))
    p.add_argument("--weights", default="imagenet", help="ImageNet weights or local MobileNetV2 .h5 file")
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    items = collect(args.data)
    paths = [p for p, _ in items]
    labels = np.array([k for _, k in items])
    all_idx = np.arange(len(items))
    train, rest = train_test_split(all_idx, test_size=.30, stratify=labels, random_state=SEED)
    val, test = train_test_split(rest, test_size=.50, stratify=labels[rest], random_state=SEED)
    with (OUT / "split.csv").open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["file", "class", "split"])
        for part, idxs in (("train", train), ("validation", val), ("test", test)):
            w.writerows([[str(paths[i].relative_to(args.data)), LABELS[labels[i]], part] for i in idxs])
    x = np.stack([image_array(p) for p in paths])
    a, ya = augment_small(x[train], labels[train])
    b, yb, c, yc = x[val], labels[val], x[test], labels[test]
    counts = {name: np.bincount(labels[ind], minlength=6).tolist()
              for name, ind in (("train", train), ("validation", val), ("test", test))}
    counts["augmented_train"] = np.bincount(ya, minlength=6).tolist()
    print("Split counts", counts, flush=True)
    svm, penalty, svm_val = train_svm(a, ya, b, yb, c)
    mobile, history = train_mobile(a, ya, b, yb, c, args.weights)
    metrics = {"labels": LABELS, "counts": counts, "svm_C": penalty, "svm_validation_F1": svm_val}
    for name, pred in (("svm", svm), ("mobilenet", mobile)):
        metrics[name] = {
            "accuracy": float(accuracy_score(yc, pred)),
            "macro_f1": float(f1_score(yc, pred, average="macro", zero_division=0)),
            "per_class_f1": f1_score(yc, pred, labels=range(6), average=None, zero_division=0).tolist(),
            "confusion": confusion_matrix(yc, pred, labels=range(6)).tolist()}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (OUT / "training_history.json").write_text(json.dumps(history, indent=2))
    with (OUT / "predictions.csv").open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["file", "actual", "svm", "mobilenet"])
        w.writerows([[str(paths[i].relative_to(args.data)), LABELS[y], LABELS[s], LABELS[m]]
                     for i, y, s, m in zip(test, yc, svm, mobile)])
    from summarize import render
    render(metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
