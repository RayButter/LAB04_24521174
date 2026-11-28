import csv
from pathlib import Path

import numpy as np
from PIL import Image

from SVM import SVM

BASE_DIR = Path(__file__).resolve().parent / "data" / "web_digits"
IMAGE_SIZE = (512, 512)
SVM_PARAMS = {"C": 100.0, "epochs": 8, "learning_rates": 0.001}
LABEL = {0: -1, 1: 1}


def get_data(split="train"):
    with (BASE_DIR / "splits.csv").open(encoding="utf-8-sig") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == split]

    if not rows:
        raise ValueError(f"No images found for split: {split}")

    images = np.empty((len(rows), IMAGE_SIZE[0] * IMAGE_SIZE[1]), dtype=np.uint8)
    labels = np.empty(len(rows), dtype=np.int8)

    for i, row in enumerate(rows):
        with Image.open(BASE_DIR / row["image"]) as source:
            rgba = source.convert("RGBA")
            background = Image.new("RGBA", rgba.size, "white")
            image = Image.alpha_composite(background, rgba).convert("L")
            image = image.resize(IMAGE_SIZE, Image.Resampling.NEAREST)
            images[i] = (255 - np.asarray(image)).reshape(-1)

        labels[i] = LABEL[int(row["label"])]

    return images, labels


if __name__ == "__main__":
    X_train, y_train = get_data("train")
    model = SVM(**SVM_PARAMS)
    model.fit(X_train, y_train)
    del X_train, y_train

    X_test, y_test = get_data("test")
    scores = model.evaluate(X_test, y_test)

    print(f"Precision: {scores['precision']:.4f}")
    print(f"Recall: {scores['recall']:.4f}")
    print(f"F1: {scores['f1']:.4f}")
