import torch
import torchvision.transforms as transforms
import pandas as pd
import os
from PIL import Image

import torchvision.models as models

class ModelInfo:
    def __init__(self, model_name, model, input_size):
        self.model_name = model_name
        self.model = model
        self.input_size = input_size

# Ensure name of key in dictioanry and the one passed to 
# modelinfo are the same
MODEL_DICT = {
        "resnet50":     ModelInfo("resnet50", 
                                models.resnet50, 
                                224),
        "resnet152":    ModelInfo("resnet152", 
                                models.resnet152, 
                                224),
        "densenet121":  ModelInfo("densenet121",
                                models.densenet121,
                                224),
        "inceptionv3":  ModelInfo("inceptionv3", 
                                models.inception_v3,
                                299),
        "resnet18":    ModelInfo("resnet18",
                                models.resnet18, 
                                224),
    }

DIRNAME_DATA_STATS = "eyepacs_data_stats"



def compute_dataset_stats(data_dir):
    """Compute mean and std for dataset normalization."""
    files = os.listdir(data_dir)
    mean = torch.zeros(3)
    std = torch.zeros(3)
    for file in files:
        img = Image.open(os.path.join(data_dir, file)).convert("RGB")
        tensor_img = transforms.ToTensor()(img)
        mask = tensor_img.sum(dim=0) > 0  # Create a mask to exclude 000 pixels
        for i in range(3):  # Iterate over the RGB channels
            mean[i] += tensor_img[i][mask].mean()
            std[i] += tensor_img[i][mask].std()
    mean /= len(files)
    std /= len(files)
    return mean.numpy(), std.numpy()


def get_dataset_stats(args, fgadr_override=False):
    """Get dataset statistics for normalization."""

    # return mean, std
    if not fgadr_override:
        dataset_dir = os.path.dirname(args.data_dir)
        path_data_stats = os.path.join(dataset_dir, DIRNAME_DATA_STATS, args.model_name)

        if not os.path.exists(path_data_stats):
            os.makedirs(path_data_stats, exist_ok=True)

        stats_file = os.path.join(path_data_stats, f"data_stats.csv")
    else:
        #get data stats from the concept file
        print(f"getting data stats from {args.path_concepts} for concept loading")
        stats_file = os.path.join(args.path_concepts, "data_stats.csv")
        if not os.path.exists(stats_file):
            raise ValueError(f"Data stats file not found: {stats_file}")
    if os.path.exists(stats_file):
        print("Loading dataset statistics...")
        data_stats = pd.read_csv(stats_file)
        mean = data_stats["mean"].values
        std = data_stats["std"].values
    else:
        train_dir = os.path.join(args.data_dir, "images_train")
        if not os.path.exists(train_dir):
            train_dir = os.path.join(args.data_dir, "images")
        if not os.path.exists(train_dir):
            raise ValueError(f"Training directory not found: {train_dir} (or ...+ <_train>)")
        print("Computing dataset statistics...")

        print(f"Using data from: {train_dir}")
        # print(f"using labels: {args.label_file}")
        mean, std = compute_dataset_stats(train_dir)
        data_stats = pd.DataFrame({"mean": mean, "std": std})
        data_stats.to_csv(stats_file, index=False)

    return mean, std


def get_transforms(args, mean=None, std=None):
    """Get appropriate transforms based on model type with controlled probabilities."""
    img_size = MODEL_DICT[args.model_name].input_size
    
    transform_list = [
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5)
    ]
    
    transform_list.append(transforms.RandomRotation(degrees=(0, 360), fill=0))  # Ensuring black padding
    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    std = [max(s, 1e-3) for s in std]

    return transforms.Compose(transform_list)
