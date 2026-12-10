
import h5py
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

# -----------------------------
# Configuration
# -----------------------------

DATASET_PATH = "data/raw/Galaxy10_DECals.h5"
OUTPUT_DIR = Path("data/processed")

RANDOM_SEED = 42
NUM_CLASSES = 10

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


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading galaxy labels...")

    # Read labels without loading all images into RAM
    with h5py.File(DATASET_PATH, "r") as file:
        labels = np.array(file["ans"]).flatten().astype(np.int64)

    indices = np.arange(len(labels))

    print(f"Total images: {len(indices)}")

    # -----------------------------
    # Stratified train-test split
    # -----------------------------

    train_indices, remaining_indices = train_test_split(
        indices,
        test_size=0.30,
        random_state=RANDOM_SEED,
        stratify=labels
    )

    # Divide remaining 30% equally into validation and test
    val_indices, test_indices = train_test_split(
        remaining_indices,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=labels[remaining_indices]
    )

    # -----------------------------
    # Calculate class weights
    # -----------------------------

    train_labels = labels[train_indices]

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(NUM_CLASSES),
        y=train_labels
    )

    # -----------------------------
    # Save split indices
    # -----------------------------

    np.savez(
        OUTPUT_DIR / "split_indices.npz",
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices
    )

    np.save(
        OUTPUT_DIR / "class_weights.npy",
        class_weights
    )

    # -----------------------------
    # Display results
    # -----------------------------

    print("\nDataset split results:")
    print(f"Training images:   {len(train_indices)}")
    print(f"Validation images: {len(val_indices)}")
    print(f"Testing images:    {len(test_indices)}")

    print("\nClass distribution in each split:")

    for class_id in range(NUM_CLASSES):
        train_count = np.sum(labels[train_indices] == class_id)
        val_count = np.sum(labels[val_indices] == class_id)
        test_count = np.sum(labels[test_indices] == class_id)

        print(
            f"Class {class_id} ({CLASS_NAMES[class_id]}): "
            f"Train={train_count}, "
            f"Val={val_count}, "
            f"Test={test_count}"
        )

    print("\nClass weights:")
    for class_id, weight in enumerate(class_weights):
        print(f"{CLASS_NAMES[class_id]}: {weight:.4f}")

    print("\nPreprocessing split completed successfully!")
    print(f"Files saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
