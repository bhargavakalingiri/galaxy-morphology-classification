# Galaxy Morphology Classification Using Deep Learning

A comparative deep learning project that classifies galaxy images into 10 morphological categories using a Custom Convolutional Neural Network (CNN) and a pretrained ResNet18 architecture.

The project explores the effectiveness of training a CNN from scratch versus transfer learning for astronomical image classification. It also incorporates Grad-CAM for visual explainability and a Streamlit application for interactive predictions.

## Project Overview

Galaxy morphology classification involves identifying galaxies based on their visual structures, such as spiral arms, smooth shapes, bars, and merging features.

This project uses the **Galaxy10 DECaLS dataset** to train and evaluate two deep learning models.

### Objectives

- Classify galaxy images into 10 morphological categories.
- Develop a custom CNN trained from scratch.
- Apply transfer learning using pretrained ResNet18.
- Compare model performance using standard classification metrics.
- Visualize model predictions using confusion matrices.
- Interpret model attention using Grad-CAM.
- Build an interactive Streamlit application for image classification.

## Dataset

**Galaxy10 DECaLS**

- Total images: 17,736
- Image dimensions: 256 × 256 × 3
- Image format: RGB
- Number of classes: 10
- Original image data type: uint8

The dataset contains galaxy images from the DESI Legacy Imaging Surveys, with morphological labels based on Galaxy Zoo classifications.

### Dataset Split

A stratified split was used to preserve class proportions across the three subsets.

| Dataset | Images | Percentage |
|---|---:|---:|
| Training | 12,415 | 70% |
| Validation | 2,660 | 15% |
| Testing | 2,661 | 15% |
| **Total** | **17,736** | **100%** |

### Galaxy Morphology Classes

| Label | Galaxy Morphology |
|---:|---|
| 0 | Disturbed Galaxies |
| 1 | Merging Galaxies |
| 2 | Round Smooth Galaxies |
| 3 | In-between Round Smooth Galaxies |
| 4 | Cigar Shaped Smooth Galaxies |
| 5 | Barred Spiral Galaxies |
| 6 | Unbarred Tight Spiral Galaxies |
| 7 | Unbarred Loose Spiral Galaxies |
| 8 | Edge-on Galaxies without Bulge |
| 9 | Edge-on Galaxies with Bulge |

### Sample Galaxy Images

![Galaxy dataset samples](results/galaxy_samples.png)

## Methodology

The project follows these stages:

1. Dataset inspection and visualization.
2. Stratified training, validation, and testing split.
3. Image preprocessing and augmentation.
4. Custom CNN development and training.
5. ResNet18 transfer learning and fine-tuning.
6. Model evaluation on the held-out test set.
7. Comparative performance analysis.
8. Grad-CAM visualization.
9. Streamlit application development.

### Image Preprocessing

- Image conversion to PyTorch tensors.
- ImageNet normalization.
- Random horizontal flipping.
- Random vertical flipping.
- Random rotation up to 15 degrees during training.

Validation and test images use normalization without random augmentation.

Class weights were calculated to help address class imbalance during training.

## Model Architectures

### 1. Custom CNN

A convolutional neural network developed and trained from scratch.

Architecture:

- Convolutional blocks: 32, 64, 128, and 256 channels.
- Batch Normalization.
- ReLU activation.
- Max Pooling.
- Adaptive Average Pooling.
- Fully connected classification layers.
- Dropout regularization.
- 10 output classes.

Total parameters: **617,770**

### 2. ResNet18 – Transfer Learning

ResNet18 was initialized using pretrained ImageNet weights.

The original ImageNet classification layer was replaced with a new fully connected layer containing 10 output neurons.

**Full fine-tuning was performed:** all ResNet18 parameters, including the convolutional backbone and the replacement classification layer, were trainable during training.

## Training Configuration

| Parameter | Custom CNN | ResNet18 |
|---|---|---|
| Initialization | Random | ImageNet pretrained |
| Training strategy | From scratch | Full fine-tuning |
| Optimizer | Adam | AdamW |
| Learning rate | 0.001 | 0.0001 |
| Batch size | 32 | 16 |
| Maximum epochs | 5 | 5 |
| Loss function | Weighted Cross Entropy | Weighted Cross Entropy |
| Weight decay | 0 | 0.0001 |
| Early stopping patience | 3 | 3 |
| Mixed precision | Enabled | Enabled |
| Random seed | 42 | 42 |

Both models used the same dataset splits, image augmentation strategy, and class weights. Optimizer, learning rate, and batch size differed between the experiments.

## Experimental Results

Both models were evaluated on the same held-out test dataset containing 2,661 images.

### Model Performance Comparison

| Metric | Custom CNN | ResNet18 |
|---|---:|---:|
| Test Accuracy | 38.03% | **78.47%** |
| Macro Precision | 42% | **76%** |
| Macro Recall | 36% | **79%** |
| Macro F1-score | 33.44% | **76.06%** |

ResNet18 achieved substantially better classification performance than the custom CNN in these experiments.

### Accuracy Comparison

![Accuracy comparison](results/accuracy_comparison.png)

### Loss Comparison

![Loss comparison](results/loss_comparison.png)

### Macro F1-score Comparison

![Macro F1 comparison](results/macro_f1_comparison.png)

### Confusion Matrices

**Custom CNN**

![Custom CNN confusion matrix](results/custom_cnn_confusion_matrix.png)

**ResNet18**

![ResNet18 confusion matrix](results/resnet18_confusion_matrix.png)

## Error Analysis

### ResNet18

ResNet18 achieved stronger performance across most morphological categories.

Its strongest-performing classes included:

- Round Smooth Galaxies.
- Cigar Shaped Smooth Galaxies.
- Edge-on Galaxies with Bulge.
- Edge-on Galaxies without Bulge.

Disturbed Galaxies and Unbarred Loose Spiral Galaxies were comparatively more challenging.

Some errors occurred between visually similar morphological categories, particularly among spiral galaxy types.

### Custom CNN

The custom CNN struggled to distinguish several morphological categories.

Notable confusion patterns included:

- In-between Round Smooth Galaxies classified as Round Smooth Galaxies.
- Barred Spiral Galaxies classified as Unbarred Tight Spiral Galaxies.
- Unbarred Loose Spiral Galaxies classified as Unbarred Tight Spiral Galaxies.

These results demonstrate the difficulty of learning complex astronomical image features using a relatively small CNN trained from scratch for only five epochs.

## Grad-CAM Explainability

Gradient-weighted Class Activation Mapping (Grad-CAM) was implemented to visualize image regions that influence the model's predictions.

This provides a visual interpretation of the model's attention during classification.

### Grad-CAM Example

![Grad-CAM example](results/gradcam/gradcam_example.png)

Grad-CAM visualizations are interpretability aids and should not be treated as proof that the model has learned scientifically meaningful astronomical features.

## Streamlit Application

An interactive Streamlit application was developed to demonstrate the trained ResNet18 model.

### Features

- Model performance dashboard.
- Dataset information.
- Galaxy morphology class guide.
- Image upload and classification.
- Predicted galaxy category.
- Prediction confidence scores.
- Class probability visualization.
- Grad-CAM heatmap and overlay.

Run the application:

```bash
streamlit run app/app.py
```


### Application Screenshots

#### Model Performance Dashboard

![Model Dashboard](screenshots/dashboard.png)

#### Dataset Information and Galaxy Morphology Guide

![Dataset Guide](screenshots/dataset_guide.png)

#### Galaxy Classification Prediction

![Galaxy Prediction](screenshots/prediction.png)

#### Grad-CAM Explainability

![Grad-CAM](screenshots/gradcam.png)


## Manual Application Testing

Ten sample images, one from each class, were manually tested using the Streamlit application.

- Correct predictions: 6
- Incorrect predictions: 4
- Observed accuracy on this small sample: 60%

This was a qualitative sanity check using a small hand-selected sample. It is not the official held-out test accuracy. The official ResNet18 test accuracy was 78.47%.

## Project Structure

```text
GALAXY_MORPHOLOGY_CLASSIFICATION/
│
├── app/
│   └── app.py
│
├── data/
│   └── sample_images/
│
├── models/
│   ├── custom_cnn_best.pth
│   └── resnet18_best.pth
│
├── notebooks/
│
├── results/
│   ├── gradcam/
│   ├── accuracy_comparison.png
│   ├── loss_comparison.png
│   ├── macro_f1_comparison.png
│   ├── model_comparison.csv
│   ├── confusion matrices
│   └── classification reports
│
├── src/
│   ├── custom_cnn.py
│   ├── resnet18_model.py
│   ├── galaxy_dataset.py
│   ├── inspect_dataset.py
│   ├── prepare_data.py
│   ├── visualize_dataset.py
│   ├── train_custom_cnn.py
│   ├── train_resnet18.py
│   ├── evaluate_custom_cnn.py
│   ├── evaluate_resnet18.py
│   ├── compare_models.py
│   ├── gradcam.py
│   ├── gradcam_examples.py
│   └── export_sample_images.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/bhargavakalingiri/galaxy-morphology-classification.git
cd galaxy-morphology-classification
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

python -m pip install --upgrade pip

# Install PyTorch with CUDA 12.8 (NVIDIA GPU)
python -m pip install torch==2.10.0+cu128 torchvision==0.25.0+cu128 --index-url https://download.pytorch.org/whl/cu128

# Install the remaining dependencies
python -m pip install -r requirements.txt

The PyTorch installation should use a compatible build for the target machine's CUDA environment or CPU.

### 4. Download the dataset

Download Galaxy10 DECaLS and place the HDF5 file at:

```text
data/raw/Galaxy10_DECals.h5
```

### 5. Prepare the dataset

```bash
python -m src.inspect_dataset
python -m src.prepare_data
```

### 6. Train the models

```bash
python -m src.train_custom_cnn
python -m src.train_resnet18
```

### 7. Evaluate and compare

```bash
python -m src.evaluate_custom_cnn
python -m src.evaluate_resnet18
python -m src.compare_models
```

### 8. Launch the application

```bash
streamlit run app/app.py
```

### Model Checkpoints and Dataset

The trained model checkpoints and original Galaxy10 DECaLS dataset are not included in this Git repository.

#### Download trained model checkpoints

Download the following files from the [GitHub Release v1.0.0](https://github.com/bhargavakalingiri/galaxy-morphology-classification/releases/tag/v1.0.0):

- `custom_cnn_best.pth` – Custom CNN trained from scratch.
- `resnet18_best.pth` – Pretrained ResNet18 with full fine-tuning.

After downloading, create a `models/` directory in the project root and place both checkpoint files inside it.

Expected structure:

```text
models/
├── custom_cnn_best.pth
└── resnet18_best.pth
```

#### Download the Galaxy10 DECaLS dataset

Download the Galaxy10 DECaLS dataset from [Zenodo](https://doi.org/10.5281/zenodo.10845026).

Place the downloaded `Galaxy10_DECals.h5` file inside:

```text
data/raw/Galaxy10_DECals.h5
```

The processed dataset splits and class weights can be generated by running:

```bash
python -m src.prepare_data
```

Once the required checkpoints and dataset are available, you can run the evaluation scripts and launch the Streamlit application.

## Limitations

- The custom CNN was trained for only five epochs.
- Galaxy morphology categories can have visually overlapping characteristics.
- The dataset contains class imbalance.
- The manual application test used only ten hand-selected images.
- Grad-CAM provides approximate visual explanations rather than definitive scientific interpretations.
- The comparison uses different optimizers, learning rates, and batch sizes, so the performance difference cannot be attributed exclusively to model architecture.

## Future Improvements

- Experiment with longer training schedules and hyperparameter tuning.
- Explore more advanced data augmentation techniques.
- Investigate class imbalance handling strategies.
- Experiment with alternative CNN architectures.
- Improve Grad-CAM localization and visualization.
- Evaluate additional pretrained architectures.
- Explore higher-resolution galaxy images.
- Investigate model calibration and prediction uncertainty.

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- h5py
- Pillow
- Streamlit
- CUDA

## References

1. Leung, W. H., & Bovy, J. (2024). *Galaxy10 DECaLS (Version 1)* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.10845026

2. Walmsley, M., et al. (2022). *Galaxy Zoo DECaLS: Detailed visual morphology measurements from volunteers and deep learning for 314,000 galaxies.* Monthly Notices of the Royal Astronomical Society, 509(3), 3966–3988. https://doi.org/10.1093/mnras/stab2093

---

**Project:** Galaxy Morphology Classification Using Deep Learning  
**Focus:** Computer Vision · Deep Learning · Transfer Learning · Explainable AI