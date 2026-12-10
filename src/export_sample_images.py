
import h5py
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image


H5_PATH = "data/raw/Galaxy10_DECals.h5"
SPLIT_PATH = "data/processed/split_indices.npz"

OUTPUT_DIR = Path("data/sample_images")

CLASS_NAMES = [
    "Disturbed Galaxies",
    "Merging Galaxies",
    "Round Smooth Galaxies",
    "In-between Round Smooth",
    "Cigar Shaped Smooth",
    "Barred Spiral Galaxies",
    "Unbarred Tight Spiral",
    "Unbarred Loose Spiral",
    "Edge-on without Bulge",
    "Edge-on with Bulge"
]


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load test indices
    splits = np.load(SPLIT_PATH)
    test_indices = splits["test_indices"]

    exported = []

    with h5py.File(H5_PATH, "r") as h5_file:

        labels = np.asarray(h5_file["ans"]).flatten()

        print("Extracting one test image per class...")
        print("=" * 50)

        for class_id, class_name in enumerate(CLASS_NAMES):

            # Find test samples belonging to this class
            matching_indices = test_indices[
                labels[test_indices] == class_id
            ]

            if len(matching_indices) == 0:
                print("No test image found:", class_name)
                continue

            image_index = int(matching_indices[0])

            image = h5_file["images"][image_index]

            filename = f"galaxy_class_{class_id}.png"

            output_path = OUTPUT_DIR / filename

            Image.fromarray(image).save(output_path)

            exported.append({
                "filename": filename,
                "class_id": class_id,
                "actual_class": class_name,
                "original_dataset_index": image_index
            })

            print(f"Saved: {filename} - {class_name}")

    # Save image labels for reference
    pd.DataFrame(exported).to_csv(
        OUTPUT_DIR / "sample_labels.csv",
        index=False
    )

    print("\nExtraction completed!")
    print("Images exported:", len(exported))
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
