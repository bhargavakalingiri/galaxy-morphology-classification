
import h5py
import matplotlib.pyplot as plt
import random

DATASET_PATH = "data/raw/Galaxy10_DECals.h5"

CLASS_NAMES = [
    "Disturbed Galaxies",
    "Merging Galaxies",
    "Round Smooth Galaxies",
    "In-between Round Smooth Galaxies",
    "Cigar Shaped Smooth Galaxies",
    "Barred Spiral Galaxies",
    "Unbarred Tight Spiral Galaxies",
    "Unbarred Loose Spiral Galaxies",
    "Edge-on Galaxies without Bulge",
    "Edge-on Galaxies with Bulge"
]

with h5py.File(DATASET_PATH, "r") as file:
    images = file["images"]
    labels = file["ans"]

    plt.figure(figsize=(15, 10))

    for class_id in range(10):
        indices = [
            i for i in range(len(labels))
            if labels[i] == class_id
        ]

        random_index = random.choice(indices)

        image = images[random_index]

        plt.subplot(2, 5, class_id + 1)
        plt.imshow(image)
        plt.title(CLASS_NAMES[class_id], fontsize=9)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig("results/galaxy_samples.png", dpi=150)
    plt.show()

print("Galaxy visualization saved!")
