
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.custom_cnn import CustomCNN
from src.galaxy_dataset import Galaxy10Dataset, eval_transform


# Configuration
H5_PATH = "data/raw/Galaxy10_DECals.h5"
SPLIT_PATH = "data/processed/split_indices.npz"
MODEL_PATH = "models/custom_cnn_best.pth"

RESULTS_DIR = "results"

BATCH_SIZE = 32
NUM_WORKERS = 4
NUM_CLASSES = 10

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

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Evaluating Custom CNN")
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Load test indices
    splits = np.load(SPLIT_PATH)
    test_indices = splits["test_indices"]

    print("Test images:", len(test_indices))

    # Load test dataset
    test_dataset = Galaxy10Dataset(
        H5_PATH,
        test_indices,
        transform=eval_transform
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        persistent_workers=True,
        prefetch_factor=2
    )

    # Load trained model
    model = CustomCNN(num_classes=NUM_CLASSES).to(device)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Loaded checkpoint from epoch:", checkpoint["epoch"])
    print("Best validation Macro F1:", checkpoint["best_val_f1"])

    all_predictions = []
    all_labels = []

    # Run inference
    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device, non_blocking=True)

            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(device.type == "cuda")
            ):
                outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.numpy())

    # Calculate metrics
    test_accuracy = accuracy_score(
        all_labels, all_predictions
    )

    test_macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    print("\nTEST RESULTS")
    print("=" * 50)
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test Macro F1: {test_macro_f1:.4f}")

    # Classification report
    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    # Save report
    with open(
        f"{RESULTS_DIR}/custom_cnn_classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(report)
        file.write(f"\nTest Accuracy: {test_accuracy:.4f}")
        file.write(f"\nTest Macro F1: {test_macro_f1:.4f}")

    # Confusion matrix
    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES))
    )

    plt.figure(figsize=(14, 11))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )

    plt.title("Custom CNN - Galaxy10 Test Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        f"{RESULTS_DIR}/custom_cnn_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    test_dataset.close()

    print("\nEvaluation completed!")
    print("Results saved in:", RESULTS_DIR)


if __name__ == "__main__":
    main()
