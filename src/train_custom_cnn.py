
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from src.custom_cnn import CustomCNN
from src.galaxy_dataset import Galaxy10Dataset, train_transform, eval_transform


# -----------------------------
# Configuration
# -----------------------------

H5_PATH = "data/raw/Galaxy10_DECals.h5"
SPLIT_PATH = "data/processed/split_indices.npz"
WEIGHTS_PATH = "data/processed/class_weights.npy"

MODEL_PATH = Path("models/custom_cnn_best.pth")
RESULTS_DIR = Path("results")

BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.001
PATIENCE = 3

NUM_WORKERS = 4
NUM_CLASSES = 10
RANDOM_SEED = 42


def train_one_epoch(model, loader, criterion, optimizer, device, scaler):

    model.train()

    running_loss = 0.0
    all_predictions = []
    all_labels = []

    progress = tqdm(loader, desc="Training")

    for images, labels in progress:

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

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        progress.set_postfix(loss=f"{loss.item():.4f}")

    epoch_loss = running_loss / len(loader.dataset)

    epoch_accuracy = accuracy_score(
        all_labels, all_predictions
    )

    epoch_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return epoch_loss, epoch_accuracy, epoch_f1


def validate(model, loader, criterion, device):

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

    epoch_loss = running_loss / len(loader.dataset)  

    epoch_accuracy = accuracy_score(
        all_labels, all_predictions
    )

    epoch_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return epoch_loss, epoch_accuracy, epoch_f1


def main():

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Training Custom CNN")
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Load dataset splits
    splits = np.load(SPLIT_PATH)

    train_indices = splits["train_indices"]
    val_indices = splits["val_indices"]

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

    # Initialize model
    model = CustomCNN(num_classes=NUM_CLASSES).to(device)
    print("Model parameters:", sum(p.numel() for p in model.parameters()))

    # Weighted loss
    class_weights = torch.tensor(
        np.load(WEIGHTS_PATH),
        dtype=torch.float32,
        device=device
    )

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )
    scaler = torch.amp.GradScaler(
        "cuda",
         enabled=(device.type == "cuda")
    )

    # Learning-rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    best_val_f1 = 0.0
    epochs_without_improvement = 0

    history = []

    # Training loop
    for epoch in range(EPOCHS):

        print(f"\n{'=' * 55}")
        print(f"Epoch {epoch + 1}/{EPOCHS}")
        print(f"{'=' * 55}")

        train_loss, train_acc, train_f1 = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            scaler
        )

        val_loss, val_acc, val_f1 = validate(
            model,
            val_loader,
            criterion,
            device
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print("\nEpoch results:")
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

        # Save best model using validation macro F1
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

        # Early stopping
        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping triggered.")
            break

    # Save training history
    import pandas as pd

    history_df = pd.DataFrame(history)
    history_df.to_csv(
        RESULTS_DIR / "custom_cnn_training_history.csv",
        index=False
    )

    train_dataset.close()
    val_dataset.close()

    print("\n" + "=" * 55)
    print("CUSTOM CNN TRAINING COMPLETED")
    print("=" * 55)

    print(f"Best validation Macro F1: {best_val_f1:.4f}")
    print(f"Model saved at: {MODEL_PATH}")
    print("Training history saved in results/")


if __name__ == "__main__":
    main()

