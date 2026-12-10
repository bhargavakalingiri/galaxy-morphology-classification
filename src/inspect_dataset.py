
import h5py
import numpy as np
from collections import Counter

DATASET_PATH = "data/raw/Galaxy10_DECals.h5"

print("Opening Galaxy10 DECaLS dataset...")

with h5py.File(DATASET_PATH, "r") as file:

    print("\nDataset keys:")
    print(list(file.keys()))

    images = file["images"]
    labels = file["ans"]

    print("\nDataset information:")
    print("Number of images:", images.shape[0])
    print("Image dimensions:", images.shape[1:])
    print("Image data type:", images.dtype)
    print("Number of labels:", labels.shape[0])

    label_values = np.array(labels).flatten()
    class_counts = Counter(label_values)

    print("\nClass distribution:")
    for class_id, count in sorted(class_counts.items()):
        print(f"Class {class_id}: {count} images")

print("\nDataset inspection completed!")
