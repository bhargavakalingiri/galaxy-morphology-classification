
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from pathlib import Path

from src.resnet18_model import ResNet18Galaxy
from src.galaxy_dataset import Galaxy10Dataset, eval_transform


# Configuration
H5_PATH = "data/raw/Galaxy10_DECals.h5"
SPLIT_PATH = "data/processed/split_indices.npz"
MODEL_PATH = "models/resnet18_best.pth"

RESULTS_DIR = Path("results/gradcam")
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

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.activations = None
        self.gradients = None

        self.target_layer = target_layer

        self.hook = target_layer.register_forward_hook(
            self.save_activation
        )

    def save_activation(self, module, inputs, output):

        self.activations = output

        output.register_hook(self.save_gradient)

    def save_gradient(self, gradient):

        self.gradients = gradient

    def generate(self, image, target_class=None):

        self.model.zero_grad(set_to_none=True)

        output = self.model(image)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        score = output[:, target_class].sum()
        score.backward()

        # Average gradients across spatial dimensions
        weights = self.gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        # Weighted combination of feature maps
        cam = (weights * self.activations).sum(dim=1)

        cam = F.relu(cam)

        # Normalize heatmap
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        # Resize heatmap to original image dimensions
        cam = F.interpolate(
            cam.unsqueeze(1),
            size=image.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        return cam.squeeze().detach().cpu().numpy(), target_class

    def close(self):

        self.hook.remove()


def denormalize(image):

    image = image.cpu() * STD + MEAN
    image = image.clamp(0, 1)

    return image.permute(1, 2, 0).numpy()


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Grad-CAM Galaxy Visualization")
    print("Device:", device)

    # Load test indices
    splits = np.load(SPLIT_PATH)
    test_indices = splits["test_indices"]

    # Select first test image
    selected_index = int(test_indices[0])

    dataset = Galaxy10Dataset(
        H5_PATH,
        [selected_index],
        transform=eval_transform
    )

    image, actual_label = dataset[0]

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

    # Target the last residual block
    target_layer = model.model.layer4[-1]

    gradcam = GradCAM(model, target_layer)

    input_image = image.unsqueeze(0).to(device)

    # Generate Grad-CAM
    heatmap, predicted_class = gradcam.generate(
        input_image
    )

    original_image = denormalize(image)

    actual_label = int(actual_label.item())

    print("\nActual class:", CLASS_NAMES[actual_label])
    print("Predicted class:", CLASS_NAMES[predicted_class])

    if actual_label == predicted_class:
        print("Prediction: Correct")
    else:
        print("Prediction: Incorrect")

    # Plot original image, heatmap and overlay
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(original_image)
    plt.title("Original Galaxy")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(heatmap, cmap="jet")
    plt.title("Grad-CAM Heatmap")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(original_image)
    plt.imshow(
        heatmap,
        cmap="jet",
        alpha=0.45
    )
    plt.title("Grad-CAM Overlay")
    plt.axis("off")

    plt.suptitle(
        f"Actual: {CLASS_NAMES[actual_label]}\n"
        f"Predicted: {CLASS_NAMES[predicted_class]}"
    )

    plt.tight_layout()

    output_path = RESULTS_DIR / "gradcam_example.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    gradcam.close()
    dataset.close()

    print("\nGrad-CAM visualization saved!")
    print("Output:", output_path)


if __name__ == "__main__":
    main()
