
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

from src.resnet18_model import ResNet18Galaxy
from src.galaxy_dataset import (
    Galaxy10Dataset,
    train_transform,
    eval_transform
)


# ---------------- CONFIGURATION ----------------

H5_PATH = "data/raw/Galaxy10_DECals.h5"
SPLIT_PATH = "data/processed/split_indices.npz"
WEIGHTS_PATH = "data/processed/class_weights.npy"

MODEL_PATH = "models/resnet18_best.pth"
HISTORY_PATH = "results/resnet18_training_history.csv"

BATCH_SIZE = 16
EPOCHS = 5
LEARNING_RATE = 0.0001
PATIENCE = 3
NUM_WORKERS = 4
NUM_CLASSES = 10
RANDOM_SEED = 42


# ---------------- REPRODUCIBILITY ----------------

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------- TRAINING FUNCTION ----------------

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device
):

    model.train()

    running_loss = 0.0
    all_predictions = []
    all_labels = []

    progress_bar = tqdm(loader, desc="Training")

    for images, labels in progress_bar:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(device.type == "cuda")
        ):

            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.detach().cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    epoch_loss = running_loss / len(loader.dataset)

    epoch_accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    epoch_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return epoch_loss, epoch_accuracy, epoch_f1


# ---------------- VALIDATION FUNCTION ----------------

def validate(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    running_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in tqdm(loader, desc="Validation"):

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(device.type == "cuda")
            ):

                outputs = model(images)
                loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    val_loss = running_loss / len(loader.dataset)

    val_accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    val_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return val_loss, val_accuracy, val_f1


# ---------------- MAIN FUNCTION ----------------

def main():

    set_seed(RANDOM_SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nResNet18 Transfer Learning")
    print("=" * 50)
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    # Load dataset splits
    splits = np.load(SPLIT_PATH)

    train_indices = splits["train_indices"]
    val_indices = splits["val_indices"]

    print("Training images:", len(train_indices))
    print("Validation images:", len(val_indices))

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

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        persistent_workers=True,
        prefetch_factor=2
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        persistent_workers=True,
        prefetch_factor=2
    )

    # Load class weights
    class_weights = torch.tensor(
        np.load(WEIGHTS_PATH),
        dtype=torch.float32
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # Create ResNet18
    model = ResNet18Galaxy(
        num_classes=NUM_CLASSES,
        pretrained=True
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda")
    )

    # Training history
    history = []

    best_val_f1 = 0.0
    epochs_without_improvement = 0

    # ---------------- TRAINING LOOP ----------------

    for epoch in range(EPOCHS):

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        print("-" * 50)

        train_loss, train_acc, train_f1 = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device
        )

        val_loss, val_acc, val_f1 = validate(
            model,
            val_loader,
            criterion,
            device
        )

        scheduler.step(val_f1)

        current_lr = optimizer.param_groups[0]["lr"]

        print("\nEpoch Results")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train Accuracy: {train_acc:.4f}")
        print(f"Train Macro F1: {train_f1:.4f}")

        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_acc:.4f}")
        print(f"Validation Macro F1: {val_f1:.4f}")

        print(f"Learning Rate: {current_lr:.6f}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "train_macro_f1": train_f1,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "learning_rate": current_lr
        })

        # Save the best model using validation Macro F1
        if val_f1 > best_val_f1:

            best_val_f1 = val_f1
            epochs_without_improvement = 0

            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_f1": best_val_f1
            }, MODEL_PATH)

            print("\nBest model checkpoint saved!")

        else:

            epochs_without_improvement += 1

        # Save training history
        pd.DataFrame(history).to_csv(
            HISTORY_PATH,
            index=False
        )

        # Early stopping
        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping triggered.")
            break

    train_dataset.close()
    val_dataset.close()

    print("\nTraining completed!")
    print("Best Validation Macro F1:", best_val_f1)
    print("Best model:", MODEL_PATH)
    print("Training history:", HISTORY_PATH)


if __name__ == "__main__":
    main()
