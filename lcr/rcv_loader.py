import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader

class CustomImageDataset(Dataset):
    def __init__(self, args, concept_id, transform=None):
        # Directory containing positive concept images
        self.image_dir = os.path.join(args.path_concepts, "continous_concepts", concept_id)
        if not os.path.exists(self.image_dir):
            raise FileNotFoundError(f"Image directory {self.image_dir} does not exist.")

        self.transform = transform
        # Load filename → pixel_count mapping
        df = pd.read_csv(os.path.join(self.image_dir, "pixel_counts.csv"))
        self.label_map = dict(zip(df.iloc[:, 0], df.iloc[:, 1]))

        # Gather all image files
        self.samples = [
            (fname, self.label_map.get(fname, 0))
            for fname in os.listdir(self.image_dir)
            if fname.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filename, label = self.samples[idx]
        path = os.path.join(self.image_dir, filename)
        image = Image.open(path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


def get_rcv_loader(args, concept_id, batch_size=64, transform=None, shuffle=True, num_workers=0):
    """
    Creates a standard DataLoader for the continuous concepts dataset.

    Parameters:
        args: namespace with attribute `path_concepts`
        concept_id: str, identifier of the concept folder
        batch_size: int
        transform: torchvision transforms to apply to images
        shuffle: bool, whether to shuffle the dataset
        num_workers: int, number of subprocesses for data loading

    Returns:
        DataLoader yielding (images, labels)
    """
    dataset = CustomImageDataset(args, concept_id, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers
    )
    return loader
