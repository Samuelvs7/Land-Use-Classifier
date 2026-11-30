"""
Shared utilities for the Land-Use Deep Learning project.
Provides dataset loading, splitting, transforms, and common helpers
used across notebooks and backend.
"""

import os
import json
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# ─── Fixed class list (alphabetical, matches folder order) ──────────────
CLASS_NAMES = [
    "agricultural", "airplane", "baseballdiamond", "beach", "buildings",
    "chaparral", "denseresidential", "forest", "freeway", "golfcourse",
    "harbor", "intersection", "mediumresidential", "mobilehomepark",
    "overpass", "parkinglot", "river", "runway", "sparseresidential",
    "storagetanks", "tenniscourt",
]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for name, idx in CLASS_TO_IDX.items()}

# ─── ImageNet statistics ────────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224

# ─── Reproducibility ───────────────────────────────────────────────────
def seed_everything(seed: int = 42):
    """Set seeds for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def seed_worker(worker_id):
    """Picklable worker_init_fn for DataLoader reproducibility across platforms."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def get_worker_init_fn(seed: int = 42):
    """Return a worker_init_fn for DataLoader reproducibility."""
    return seed_worker

def get_generator(seed: int = 42):
    """Return a torch Generator for DataLoader shuffling."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g

# ─── Device selection ──────────────────────────────────────────────────
def get_device():
    """Return the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

# ─── Transforms ────────────────────────────────────────────────────────
def get_train_transform():
    """Augmented transform for training images."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomChoice([
            transforms.RandomRotation((0, 0)),
            transforms.RandomRotation((90, 90)),
            transforms.RandomRotation((180, 180)),
            transforms.RandomRotation((270, 270)),
        ]),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.0),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

def get_eval_transform():
    """Transform for validation and test images (no augmentation)."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

# ─── Dataset class ─────────────────────────────────────────────────────
class LandUseDataset(Dataset):
    """PyTorch Dataset for UC Merced Land Use images."""

    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        label = self.labels[idx]
        if self.transform:
            img = self.transform(img)
        return img, label

# ─── Load all image paths and labels ───────────────────────────────────
def load_dataset(dataset_root):
    """
    Scan dataset_root/Images/<class>/*.tif and return
    (image_paths, labels) sorted by class name.
    """
    images_dir = os.path.join(dataset_root, "Images")
    paths, labels = [], []
    for class_name in sorted(os.listdir(images_dir)):
        class_dir = os.path.join(images_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        if class_name not in CLASS_TO_IDX:
            continue
        label = CLASS_TO_IDX[class_name]
        for fname in sorted(os.listdir(class_dir)):
            fpath = os.path.join(class_dir, fname)
            if os.path.isfile(fpath):
                paths.append(fpath)
                labels.append(label)
    return paths, labels

# ─── Stratified split ──────────────────────────────────────────────────
def split_dataset(paths, labels, seed=42):
    """
    Two-stage stratified split: 70% train, 15% val, 15% test.
    Returns (train_paths, train_labels, val_paths, val_labels,
             test_paths, test_labels).
    """
    from sklearn.model_selection import train_test_split  # only needed for training

    # Stage 1: split off 30% (val + test) from train
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        paths, labels, test_size=0.30, random_state=seed, stratify=labels
    )
    # Stage 2: split the 30% equally into val (15%) and test (15%)
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels, test_size=0.50, random_state=seed, stratify=temp_labels
    )
    return train_paths, train_labels, val_paths, val_labels, test_paths, test_labels

def save_split_metadata(train_paths, val_paths, test_paths, save_path):
    """Save split file lists so the exact split can be reproduced."""
    metadata = {
        "train": train_paths,
        "val": val_paths,
        "test": test_paths,
    }
    with open(save_path, "w") as f:
        json.dump(metadata, f, indent=2)

def load_split_metadata(save_path):
    """Load split metadata from JSON file."""
    with open(save_path, "r") as f:
        return json.load(f)

# ─── DataLoader helpers ────────────────────────────────────────────────
def create_dataloaders(train_paths, train_labels, val_paths, val_labels,
                       test_paths, test_labels, batch_size=16, num_workers=2,
                       seed=42):
    """Create train, val, test DataLoaders."""
    device = get_device()
    pin = device.type == "cuda"
    if os.name == "nt":
        num_workers = 0  # Avoid Windows multiprocessing spawn overhead/pickling issues

    train_ds = LandUseDataset(train_paths, train_labels, get_train_transform())
    val_ds   = LandUseDataset(val_paths, val_labels, get_eval_transform())
    test_ds  = LandUseDataset(test_paths, test_labels, get_eval_transform())

    common = dict(num_workers=num_workers, pin_memory=pin,
                  worker_init_fn=get_worker_init_fn(seed),
                  generator=get_generator(seed))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **common)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **common)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False, **common)

    return train_loader, val_loader, test_loader
