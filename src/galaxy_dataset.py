
import h5py
import numpy as np
import torch

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


# ImageNet normalization
# We'll use the same normalization for both CNN models
NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)


# Training transformations
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=NORMALIZE_MEAN,
        std=NORMALIZE_STD
    )
])


# Validation and testing transformations
eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=NORMALIZE_MEAN,
        std=NORMALIZE_STD
    )
])


class Galaxy10Dataset(Dataset):

    def __init__(self, h5_path, indices, transform=None):

        self.h5_path = str(h5_path)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.transform = transform

        self.file = None

        # Read labels once; images remain on disk
        with h5py.File(self.h5_path, "r") as h5_file:
            self.labels = np.asarray(h5_file["ans"]).flatten()

        if len(self.labels) == 0:
            raise ValueError("Dataset contains no labels.")

        if np.any(self.indices < 0) or np.any(
            self.indices >= len(self.labels)
        ):
            raise IndexError("Dataset indices are out of range.")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):

        # Open HDF5 lazily when an image is requested
        if self.file is None:
            self.file = h5py.File(self.h5_path, "r")

        actual_index = self.indices[index]

        # Read one image from the HDF5 file
        image = self.file["images"][actual_index]

        label = int(self.labels[actual_index])

        # Convert NumPy image to PIL RGB image
        image = Image.fromarray(image)

        # Apply transformations
        if self.transform is not None:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["file"] = None
        return state

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None
   
