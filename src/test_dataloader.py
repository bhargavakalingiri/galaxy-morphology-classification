
import numpy as np
import torch
import time
from torch.utils.data import DataLoader

from src.galaxy_dataset import (
    Galaxy10Dataset,
    train_transform,
    eval_transform
)


# Paths
H5_PATH = "data/raw/Galaxy10_DECals.h5"
SPLIT_PATH = "data/processed/split_indices.npz"
WEIGHTS_PATH = "data/processed/class_weights.npy"

BATCH_SIZE = 32


def main():

    print("Loading dataset split indices...")

    splits = np.load(SPLIT_PATH)

    train_indices = splits["train_indices"]
    val_indices = splits["val_indices"]
    test_indices = splits["test_indices"]

    # Create datasets
    train_dataset = Galaxy10Dataset(
        H5_PATH,
        train_indices,
        transform=train_transform
    )

    val_dataset = Galaxy10Dataset(
        H5_PATH,
        val_indices,
        transform=eval_transform
    )

    test_dataset = Galaxy10Dataset(
        H5_PATH,
        test_indices,
        transform=eval_transform
    )

    # GPU availability
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nDevice: {device}")

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        persistent_workers=True,
        prefetch_factor=2,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        persistent_workers=True,
        prefetch_factor=2,
        pin_memory=(device.type == "cuda")
    )

    test_loader = DataLoader(
            test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=4,
            persistent_workers=True,
            prefetch_factor=2,
    )

    print("\nComparing DataLoader worker configurations...")

    for workers in [0, 2, 4]:
        print(f"\nTesting num_workers={workers}...")

        loader_kwargs = {
            "batch_size": BATCH_SIZE,
            "shuffle": True,
            "num_workers": workers,
            "pin_memory": (device.type == "cuda")
        }

        if workers > 0:
            loader_kwargs["persistent_workers"] = True
            loader_kwargs["prefetch_factor"] = 2

        benchmark_loader = DataLoader(
            train_dataset,
            **loader_kwargs
        )

        iterator = iter(benchmark_loader)

        # Warm-up: first 3 batches
        for _ in range(3):
            next(iterator)

        # Measure the next 17 batches
        start = time.perf_counter()

        for _ in range(17):
            next(iterator)

        elapsed = time.perf_counter() - start

        print(f"Time for 17 batches: {elapsed:.2f} seconds")
        print(f"Average time per batch: {elapsed / 17:.3f} seconds")

        del iterator
        del benchmark_loader

    # Get one training batch
    print("\nChecking training batch...")

    images, labels = next(iter(train_loader))

    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Image data type:", images.dtype)
    print("Label data type:", labels.dtype)

    print("Image minimum:", images.min().item())
    print("Image maximum:", images.max().item())

    # Transfer batch to GPU
    images = images.to(device)
    labels = labels.to(device)

    print("\nGPU transfer successful!")
    print("Images device:", images.device)
    print("Labels device:", labels.device)

    # Class weights
    class_weights = np.load(WEIGHTS_PATH)

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device
    )

    print("\nClass weights tensor:")
    print(class_weights)

    print("\nDataLoader information:")
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Testing batches:", len(test_loader))

    print("\nAll DataLoader checks passed!")

    # Close HDF5 files
    train_dataset.close()
    val_dataset.close()
    test_dataset.close()


if __name__ == "__main__":
    main()
