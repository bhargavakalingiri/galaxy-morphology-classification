
import sys
from pathlib import Path

import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms


# Add project root to Python path
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.resnet18_model import ResNet18Galaxy
from src.gradcam import GradCAM


# ---------------- CONFIGURATION ----------------

MODEL_PATH = ROOT_DIR / "models" / "resnet18_best.pth"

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

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])


# ---------------- MODEL LOADING ----------------

@st.cache_resource
def load_model():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = ResNet18Galaxy(
        num_classes=NUM_CLASSES,
        pretrained=False
    ).to(device)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, device


# ---------------- PREDICTION ----------------

def predict(model, device, image):

    image_tensor = transform(image)
    input_tensor = image_tensor.unsqueeze(0).to(device)

    with torch.no_grad():

        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)

    predicted_class = probabilities.argmax(dim=1).item()
    confidence = probabilities[0, predicted_class].item()

    return (
        image_tensor,
        input_tensor,
        predicted_class,
        confidence,
        probabilities[0].cpu().numpy()
    )


# ---------------- GRAD-CAM ----------------

def generate_gradcam(model, device, input_tensor, predicted_class):

    target_layer = model.model.layer4[-1]

    gradcam = GradCAM(model, target_layer)

    try:
        with torch.enable_grad():

            heatmap, _ = gradcam.generate(
                input_tensor,
                target_class=predicted_class
            )

    finally:
        gradcam.close()

    return heatmap


# ---------------- STREAMLIT INTERFACE ----------------

st.set_page_config(
    page_title="Galaxy Morphology Classifier",
    page_icon="🔭",
    layout="wide"
)

st.title("🔭 Galaxy Morphology Classification")

st.markdown(
    """
    ### Deep Learning-Based Galaxy Classification

    Upload an astronomical galaxy image to classify its morphology
    using a pretrained ResNet18 model and visualize its prediction
    with Grad-CAM explainability.
    """
)

st.divider()

# ---------------- MODEL PERFORMANCE DASHBOARD ----------------

st.header("📊 Model Performance Dashboard")
# Load trained model
try:
    model, device = load_model()

    st.sidebar.success("ResNet18 model loaded successfully")
    st.sidebar.write("Device:", str(device))
    st.sidebar.write("Architecture: ResNet18")

except Exception as error:
    st.error(f"Could not load model: {error}")
    st.stop()

st.markdown(
    """
    Performance comparison of our custom CNN and pretrained
    ResNet18 architecture on the same held-out Galaxy10 test set.
    """
)

# Test metrics
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Custom CNN Accuracy",
        "38.03%"
    )

with col2:
    st.metric(
        "ResNet18 Accuracy",
        "78.47%",
        delta="+40.44 percentage points"
    )

with col3:
    st.metric(
        "Custom CNN Macro F1",
        "0.3344"
    )

with col4:
    st.metric(
        "ResNet18 Macro F1",
        "0.7606",
        delta="+0.4262"
    )

# Accuracy comparison
st.subheader("Test Accuracy Comparison")

accuracy_comparison = {
    "Model": ["Custom CNN", "ResNet18"],
    "Test Accuracy (%)": [38.03, 78.47]
}

st.bar_chart(
    accuracy_comparison,
    x="Model",
    y="Test Accuracy (%)"
)

# Macro F1 comparison
st.subheader("Test Macro F1 Comparison")

f1_comparison = {
    "Model": ["Custom CNN", "ResNet18"],
    "Test Macro F1": [0.3344, 0.7606]
}

st.bar_chart(
    f1_comparison,
    x="Model",
    y="Test Macro F1"
)

# Dataset information
st.divider()

st.header("🔭 Dataset Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Images", "17,736")

with col2:
    st.metric("Galaxy Classes", "10")

with col3:
    st.metric("Image Resolution", "256 × 256")

st.markdown(
    """
    **Dataset:** Galaxy10 DECaLS

    **Training split:** 12,415 images

    **Validation split:** 2,660 images

    **Test split:** 2,661 images

    **Models:** Custom CNN and ResNet18 Transfer Learning
    """
)

st.info(
    "All reported test metrics were calculated using the same "
    "held-out test split of 2,661 images."
)


# ---------------- GALAXY MORPHOLOGY GUIDE ----------------

st.header("🌌 Galaxy Morphology Guide")

st.markdown(
    """
    Explore the 10 galaxy morphology categories included
    in the Galaxy10 DECaLS dataset.
    """
)

GALAXY_DESCRIPTIONS = [
    (
        "Disturbed Galaxies",
        "Galaxies with irregular or disrupted structures. "
        "Their appearance may indicate gravitational interactions "
        "or other processes."
    ),
    (
        "Merging Galaxies",
        "Two or more galaxies interacting or combining, often "
        "showing distorted shapes and tidal features."
    ),
    (
        "Round Smooth Galaxies",
        "Smooth, approximately circular or elliptical-looking "
        "galaxies without clearly visible spiral arms."
    ),
    (
        "In-between Round Smooth",
        "Smooth galaxies with shapes between round and more "
        "elongated elliptical appearances."
    ),
    (
        "Cigar Shaped Smooth",
        "Highly elongated, smooth galaxies with a narrow, "
        "cigar-like appearance."
    ),
    (
        "Barred Spiral Galaxies",
        "Spiral galaxies with a central elongated bar-shaped "
        "structure from which spiral arms extend."
    ),
    (
        "Unbarred Tight Spiral",
        "Spiral galaxies with tightly wound arms and no obvious "
        "central bar."
    ),
    (
        "Unbarred Loose Spiral",
        "Spiral galaxies with more loosely wound arms and no "
        "obvious central bar."
    ),
    (
        "Edge-on without Bulge",
        "Disk galaxies viewed nearly edge-on, with no prominent "
        "central bulge visible."
    ),
    (
        "Edge-on with Bulge",
        "Disk galaxies viewed nearly edge-on, showing a prominent "
        "central bulge."
    )
]

for index, (name, description) in enumerate(GALAXY_DESCRIPTIONS):

    with st.expander(f"Class {index}: {name}"):

        st.write(description)

st.info(
    "These descriptions provide simplified visual characteristics "
    "of the morphology categories used in Galaxy10 DECaLS."
)


st.divider()

# ---------------- GALAXY IMAGE UPLOAD ----------------

st.header("🔬 Galaxy Classification")

uploaded_file = st.file_uploader(
    "Upload a galaxy image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    # Resize uploaded image to training dimensions
    image = image.resize((256, 256))

    st.subheader("Uploaded Galaxy")

    st.image(
        image,
        caption="Input Galaxy Image",
        width=350
    )

    if st.button("Classify Galaxy", type="primary"):

        with st.spinner("Analyzing galaxy morphology..."):

            image_tensor, input_tensor, predicted_class, confidence, probabilities = predict(
                model,
                device,
                image
            )

            heatmap = generate_gradcam(
                model,
                device,
                input_tensor,
                predicted_class
            )

        # Prediction result
        st.divider()
        st.subheader("Classification Result")

        st.success(
            f"Predicted Galaxy Class: {CLASS_NAMES[predicted_class]}"
        )

        st.metric(
            "Prediction Confidence",
            f"{confidence * 100:.2f}%"
        )

        # Confidence for all classes
        st.subheader("Class Probabilities")

        probability_data = {
            CLASS_NAMES[i]: float(probabilities[i])
            for i in range(NUM_CLASSES)
        }

        st.bar_chart(probability_data)

        # Grad-CAM
        st.divider()
        st.subheader("Grad-CAM Explainability")

        original = np.asarray(image).astype(np.float32) / 255.0

        heatmap_colored = plt.get_cmap("jet")(heatmap)[..., :3]

        overlay = (
            0.55 * original +
            0.45 * heatmap_colored
        )

        overlay = np.clip(overlay, 0, 1)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.image(
                original,
                caption="Original Galaxy",
                use_container_width=True
            )

        with col2:
            st.image(
                heatmap,
                caption="Grad-CAM Heatmap",
                clamp=True,
                use_container_width=True
            )

        with col3:
            st.image(
                overlay,
                caption="Grad-CAM Overlay",
                use_container_width=True
            )

        st.info(
            "Grad-CAM highlights image regions that contribute "
            "to the model's selected prediction. It is an "
            "explanation aid, not proof of scientific reasoning."
        )

else:

    st.info(
        "Upload a galaxy image to begin classification."
    )

st.divider()

st.caption(
    "Galaxy Morphology Classification with CNNs | "
    "Custom CNN vs ResNet18 | Explainable AI"
)
