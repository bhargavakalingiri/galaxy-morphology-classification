
import torch
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import DataLoader

from src.resnet18_model import ResNet18Galaxy
from src.galaxy_dataset import Galaxy10Dataset, eval_transform
from src.gradcam import GradCAM, denormalize


# Configuration
H5_PATH = "data/raw/Galaxy10_DECals.h5"
SPLIT_PATH = "data/processed/split_indices.npz"
MODEL_PATH = "models/resnet18_best.pth"

OUTPUT_DIR = Path("results/gradcam/examples")

BATCH_SIZE = 32
NUM_WORKERS = 4
NUM_CLASSES = 10

EXAMPLES_PER_GROUP = 5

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


def find_examples(model, loader, device):

    correct_examples = []
    incorrect_examples = []

    model.eval()

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device, non_blocking=True)

            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(device.type == "cuda")
            ):

                outputs = model(images)

            predictions = outputs.argmax(dim=1)

            for i in range(len(labels)):

                actual = int(labels[i].item())
                predicted = int(predictions[i].item())

                example = (
                    images[i].cpu(),
                    actual,
                    predicted
                )

                if actual == predicted:

                    if len(correct_examples) < EXAMPLES_PER_GROUP:
                        correct_examples.append(example)

                else:

                    if len(incorrect_examples) < EXAMPLES_PER_GROUP:
                        incorrect_examples.append(example)

                if (
                    len(correct_examples) >= EXAMPLES_PER_GROUP
                    and len(incorrect_examples) >= EXAMPLES_PER_GROUP
                ):
                    return correct_examples, incorrect_examples

    return correct_examples, incorrect_examples


def save_visualization(
    image,
    actual,
    predicted,
    heatmap,
    group,
    number
):

    original_image = denormalize(image)

    figure, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(original_image)
    axes[0].set_title("Original Galaxy")
    axes[0].axis("off")

    axes[1].imshow(heatmap, cmap="jet")
    axes[1].set_title("Grad-CAM Heatmap")
    axes[1].axis("off")

    axes[2].imshow(original_image)
    axes[2].imshow(heatmap, cmap="jet", alpha=0.45)
    axes[2].set_title("Grad-CAM Overlay")
    axes[2].axis("off")

    figure.suptitle(
        f"{group} Example {number}\n"
        f"Actual: {CLASS_NAMES[actual]} | "
        f"Predicted: {CLASS_NAMES[predicted]}"
    )

    figure.tight_layout()

    filename = f"{group.lower()}_{number}.png"

    figure.savefig(
        OUTPUT_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(figure)

    print("Saved:", filename)


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Grad-CAM Example Generation")
    print("Device:", device)

    # Load test split
    splits = np.load(SPLIT_PATH)
    test_indices = splits["test_indices"]

    dataset = Galaxy10Dataset(
        H5_PATH,
        test_indices,
        transform=eval_transform
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda")
    )

    # Load trained ResNet18
    model = ResNet18Galaxy(
        num_classes=NUM_CLASSES,
        pretrained=False
    ).to(device)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Loaded ResNet18 checkpoint.")

    # Find correct and incorrect predictions
    correct, incorrect = find_examples(
        model,
        loader,
        device
    )

    dataset.close()

    print("\nCorrect examples found:", len(correct))
    print("Incorrect examples found:", len(incorrect))

    # Set up Grad-CAM
    target_layer = model.model.layer4[-1]
    gradcam = GradCAM(model, target_layer)

    # Generate visualizations
    groups = [
        ("Correct", correct),
        ("Incorrect", incorrect)
    ]

    for group_name, examples in groups:

        for number, (image, actual, predicted) in enumerate(
            examples, start=1
        ):

            input_image = image.unsqueeze(0).to(device)

            heatmap, _ = gradcam.generate(
                input_image,
                target_class=predicted
            )

            save_visualization(
                image,
                actual,
                predicted,
                heatmap,
                group_name,
                number
            )

    gradcam.close()

    print("\nGrad-CAM generation completed!")
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
