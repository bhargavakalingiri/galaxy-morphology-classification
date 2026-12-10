
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# File paths
CUSTOM_HISTORY = "results/custom_cnn_training_history.csv"
RESNET_HISTORY = "results/resnet18_training_history.csv"

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def load_histories():

    custom = pd.read_csv(CUSTOM_HISTORY)
    resnet = pd.read_csv(RESNET_HISTORY)

    return custom, resnet


def plot_comparison(custom, resnet, metric, title, ylabel, filename):

    plt.figure(figsize=(10, 6))

    plt.plot(
        custom["epoch"],
        custom[f"train_{metric}"],
        marker="o",
        label="Custom CNN - Training"
    )

    plt.plot(
        custom["epoch"],
        custom[f"val_{metric}"],
        marker="o",
        linestyle="--",
        label="Custom CNN - Validation"
    )

    plt.plot(
        resnet["epoch"],
        resnet[f"train_{metric}"],
        marker="s",
        label="ResNet18 - Training"
    )

    plt.plot(
        resnet["epoch"],
        resnet[f"val_{metric}"],
        marker="s",
        linestyle="--",
        label="ResNet18 - Validation"
    )

    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / filename,
        dpi=300
    )

    plt.close()

    print("Saved:", filename)


def main():

    print("Loading training histories...")

    custom, resnet = load_histories()

    # Plot loss comparison
    plot_comparison(
        custom,
        resnet,
        metric="loss",
        title="Training and Validation Loss Comparison",
        ylabel="Loss",
        filename="loss_comparison.png"
    )

    # Plot accuracy comparison
    plot_comparison(
        custom,
        resnet,
        metric="accuracy",
        title="Training and Validation Accuracy Comparison",
        ylabel="Accuracy",
        filename="accuracy_comparison.png"
    )

    # Plot Macro F1 comparison
    plot_comparison(
        custom,
        resnet,
        metric="macro_f1",
        title="Training and Validation Macro F1 Comparison",
        ylabel="Macro F1 Score",
        filename="macro_f1_comparison.png"
    )

    # Final test results
    comparison = pd.DataFrame({

        "Model": [
            "Custom CNN",
            "ResNet18"
        ],

        "Test Accuracy": [
            0.3803,
            0.7847
        ],

        "Test Macro F1": [
            0.3344,
            0.7606
        ]
    })

    comparison.to_csv(
        RESULTS_DIR / "model_comparison.csv",
        index=False
    )

    print("\nFINAL MODEL COMPARISON")
    print("=" * 55)
    print(comparison.to_string(index=False))

    print("\nAll comparison files saved successfully!")


if __name__ == "__main__":
    main()
