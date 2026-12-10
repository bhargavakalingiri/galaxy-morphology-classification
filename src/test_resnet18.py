
import torch

from src.resnet18_model import ResNet18Galaxy


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Create ResNet18 model
    model = ResNet18Galaxy(
        num_classes=10,
        pretrained=True
    ).to(device)

    # Create a sample batch
    dummy_images = torch.randn(
        4, 3, 256, 256
    ).to(device)

    # Test forward pass
    model.eval()

    with torch.no_grad():
        outputs = model(dummy_images)

    print("Input shape:", dummy_images.shape)
    print("Output shape:", outputs.shape)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("Total parameters:", f"{total_params:,}")
    print("Trainable parameters:", f"{trainable_params:,}")

    print("\nResNet18 test successful!")


if __name__ == "__main__":
    main()
