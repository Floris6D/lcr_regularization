import torchvision.transforms as transforms
import os
from pathlib import Path
import yaml
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
try:
    from lcr.elements.elements.classes import ConceptElementDatasetCreator, ElementImage, Element
except ModuleNotFoundError:
    from elements.classes import ConceptElementDatasetCreator, ElementImage, Element


class TransformedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __getitem__(self, idx):
        x, y = self.dataset[idx]
        if self.transform:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.dataset)


class SwitchableDataLoader:
    def __init__(self, clean_loader, spurious_loader, start_spurious=True):
        self.clean_loader = clean_loader
        self.spurious_loader = spurious_loader
        self.use_spurious = start_spurious
        self.dataset = clean_loader #TODO might be an issue keep in mind
        self.clean_loader.spurious_fraction = 0.0
        self.spurious_loader.spurious_fraction = 0.0

    def __iter__(self):
        return iter(self.spurious_loader if self.use_spurious else self.clean_loader)

    def __len__(self):
        return len(self.spurious_loader if self.use_spurious else self.clean_loader)

    def turn_spurious_on(self):
        self.use_spurious = True

    def turn_spurious_off(self):
        self.use_spurious = False
    
def circle_or_square_dataset(val=False, val_factor=0.40, always_striped=True, trans_flag=True, seed=42, print_flag=False):
    base_path = Path(__file__).parent
    if always_striped:
        filename_pos = base_path / "configs/circle_or_square_always_striped.yaml"
    else:
        filename_pos = base_path / "configs/circle_or_square.yaml"

    with open(filename_pos, "r") as fp:
        config_pos = yaml.safe_load(fp)
    if val:
        n = config_pos["dataset"]["params"]["dataset_kwargs"]["n"]
        config_pos["dataset"]["params"]["dataset_kwargs"]["n"] = int(n / val_factor)
    config_pos["dataset"]["params"]["dataset_kwargs"]["loc_seed"] = seed
    config_pos["dataset"]["params"]["dataset_kwargs"]["element_seed"] = int(10 * seed ** 0.5)
    dataset_creator_pos = ConceptElementDatasetCreator(**config_pos["dataset"]["params"])

    # Positive classes: square and circle
    dataset_squares = dataset_creator_pos("0")
    dataset_circles = dataset_creator_pos("1")
    dataset_squares.set_all_labels(1)
    dataset_circles.set_all_labels(1)

    # Load negatives
    filename_neg = base_path / "configs/no_circleORsquare.yaml"
    with open(filename_neg, "r") as fp:
        config_neg = yaml.safe_load(fp)
    if val:
        n = config_neg["dataset"]["params"]["dataset_kwargs"]["n"]
        config_neg["dataset"]["params"]["dataset_kwargs"]["n"] = int(n / val_factor)
    config_neg["dataset"]["params"]["dataset_kwargs"]["loc_seed"] = int(7 * seed ** 0.4)
    config_neg["dataset"]["params"]["dataset_kwargs"]["element_seed"] = int(5 * seed ** 0.7)
    dataset_creator_neg = ConceptElementDatasetCreator(**config_neg["dataset"]["params"])
    dataset_negative = dataset_creator_neg("0")
    dataset_negative.set_all_labels(0)

    # Balance all three
    min_len = min(len(dataset_squares), len(dataset_circles), len(dataset_negative))
    if print_flag:
        print(f"Balancing to {min_len} examples per class (from square={len(dataset_squares)}, circle={len(dataset_circles)}, negative={len(dataset_negative)})")

    def subset(dataset, n, seed_offset=0):
        generator = torch.Generator().manual_seed(seed + seed_offset)
        indices = torch.randperm(len(dataset), generator=generator)[:n]
        return torch.utils.data.Subset(dataset, indices)

    dataset_squares = subset(dataset_squares, min_len, seed_offset=0)
    dataset_circles = subset(dataset_circles, min_len, seed_offset=1)
    dataset_negative = subset(dataset_negative, min_len, seed_offset=2)

    # Combine
    dataset = torch.utils.data.ConcatDataset([dataset_squares, dataset_circles, dataset_negative])
    if trans_flag:
        dataset = TransformedDataset(dataset, get_transforms(print_flag=print_flag))
    dataset.num_classes = 2
    return dataset


def plot_binary_concept_dataset(dataset, num_images=15, savefig=None):
    """
    Plots random samples from a binary concept dataset with their labels shown above.
    Assumes labels are 0 or 1.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    rows = num_images // 5 + int(num_images % 5 != 0)
    fig, axes = plt.subplots(rows, 5, figsize=(15, 3 * rows))
    axes = axes.flatten()

    for i in range(num_images):
        idx = random.randint(0, len(dataset) - 1)
        img, label = dataset[idx]
        img_np = img.numpy().transpose(1, 2, 0)
        img_np = np.clip((img_np * 0.25 + 0.5), 0, 1)  # approximate inverse normalization

        ax = axes[i]
        ax.imshow(img_np)
        ax.set_title(f"Label: {label.item()}")
        ax.axis('off')

    for j in range(num_images, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    if savefig:
        plt.savefig(savefig)
    plt.show()

def squares_dataset(val = False, val_factor = 0.40, squares_always_stripes = False,trans_flag=True, seed = 42, print_flag = False):
    if print_flag: print("Getting square datasets")
    #Positive dataset_getting
    if squares_always_stripes and print_flag:
        print("Getting dataset where squares always have diagonal stripes")
    elif print_flag:
        print("Getting dataset with squares")
    base_path = Path(__file__).parent
    if squares_always_stripes:
        filename = base_path / Path("configs/square_always_diagonal.yaml")   
    else:
        filename = base_path / Path("configs/base.yaml") 
    with open(filename, "r") as fp:
        config_pos = yaml.safe_load(fp)
    if val:
        n = config_pos["dataset"]["params"]["dataset_kwargs"]["n"]
        config_pos["dataset"]["params"]["dataset_kwargs"]["n"] = int(n/val_factor)
    #Set seed
    config_pos["dataset"]["params"]["dataset_kwargs"]["loc_seed"] = seed 
    config_pos["dataset"]["params"]["dataset_kwargs"]["element_seed"] = int(10*seed**0.5)
    dataset_creator_pos =  ConceptElementDatasetCreator(**config_pos["dataset"]["params"])
    dataset_positive = dataset_creator_pos("0") #first class corresponds to square with diagonal stripes
    

    #Negative dataset_getting
    if print_flag: print("Getting dataset without squares")

    filename = base_path / Path("configs/no_squares.yaml")
    with open(filename, "r") as fp:
        config_neg = yaml.safe_load(fp)
    if val:
        n = config_neg["dataset"]["params"]["dataset_kwargs"]["n"]
        config_neg["dataset"]["params"]["dataset_kwargs"]["n"] = int(n/val_factor)
    #Set seed
    config_neg["dataset"]["params"]["dataset_kwargs"]["loc_seed"] = int(7*seed**0.4)
    config_neg["dataset"]["params"]["dataset_kwargs"]["element_seed"] = int(5*seed**0.7)
    dataset_creator_neg =  ConceptElementDatasetCreator(**config_neg["dataset"]["params"])
    dataset_negative  = dataset_creator_neg("0") #first class corresponds to random

    #Set all positive labels to 1, negative labels to 0
    dataset_positive.set_all_labels(1)
    dataset_negative.set_all_labels(0)

    #Concatenate the two datasets
    dataset = torch.utils.data.ConcatDataset([dataset_positive,dataset_negative])
    #get normalizing transform
    if trans_flag:
        dataset = TransformedDataset(dataset, get_transforms(print_flag=print_flag))
    #Needed later for the model to know the number of classes
    dataset.num_classes = 2
    return dataset

def get_concept_squares(print_flag = False):
    if print_flag: print("Getting datasets for concept: squares")
    #Get dataset with ony squares
    if print_flag: print("Getting square dataset")
    base_path = Path(__file__).parent
    filename = base_path / Path("configs/base.yaml")
    with open(filename, "r") as fp:
        config_square = yaml.safe_load(fp)
    config_square["dataset"]["params"]["dataset_kwargs"]["n"] = 100 #TODO: fix hardcode
    dataset_creator_square =  ConceptElementDatasetCreator(**config_square["dataset"]["params"])
    positive_dataset = dataset_creator_square("square")

    #Get dataset with only non-squares
    if print_flag: print("Getting non-square dataset")
    filename = base_path / Path("configs/no_squares.yaml")
    with open(filename, "r") as fp:
        config_nosq = yaml.safe_load(fp)
    config_nosq["dataset"]["params"]["dataset_kwargs"]["n"] = config_square["dataset"]["params"]["dataset_kwargs"]["n"]
    dataset_creator_nosq =  ConceptElementDatasetCreator(**config_nosq["dataset"]["params"])
    negative_dataset = dataset_creator_nosq("0") #first class corresponds to random
    #get normalizing transform
    trans = get_transforms(print_flag=print_flag)
    positive_dataset.transform = trans
    negative_dataset.transform = trans
    return positive_dataset, negative_dataset

def get_concept(concept, print_flag = False):
    options = ["square", "circle", "triangle"]
    if concept not in options:
        raise ValueError(f"Concept {concept} not recognized. Available concepts: {options}")
    if print_flag: print(f"Getting datasets for concept: {concept}")
    #Get dataset with ony the concept
    if print_flag: print("Getting square dataset")
    base_path = Path(__file__).parent
    filename = base_path / Path("configs/base.yaml")
    with open(filename, "r") as fp:
        config_concept = yaml.safe_load(fp)
    config_concept["dataset"]["params"]["dataset_kwargs"]["n"] = 100 #TODO: fix hardcode
    dataset_creator_concept =  ConceptElementDatasetCreator(**config_concept["dataset"]["params"])
    positive_dataset = dataset_creator_concept(concept)

    #Get dataset with only non-concept
    if print_flag: print("Getting non-square dataset")
    filename = base_path / Path(f"configs/no_{concept}s.yaml")
    with open(filename, "r") as fp:
        config_nocn = yaml.safe_load(fp)
    config_nocn["dataset"]["params"]["dataset_kwargs"]["n"] = config_concept["dataset"]["params"]["dataset_kwargs"]["n"]
    dataset_creator_nosq =  ConceptElementDatasetCreator(**config_nocn["dataset"]["params"])
    negative_dataset = dataset_creator_nosq("0") #first class corresponds to random
    #get normalizing transform
    trans = get_transforms(print_flag=print_flag)
    positive_dataset.transform = trans
    negative_dataset.transform = trans
    return positive_dataset, negative_dataset

def get_base(with_transform=True):
    if with_transform:
        print("Getting base dataset")

    base_path = Path(__file__).parent
    filename = base_path / Path("configs/base.yaml")
    with open(filename, "r") as fp:
        config = yaml.safe_load(fp)

    dataset_creator = ConceptElementDatasetCreator(**config["dataset"]["params"])

    # Class 0 = square → label 1
    dataset_pos = dataset_creator("0")
    dataset_pos.set_all_labels(1)
    # Classes 1–4 = non-square → label 0
    datasets_neg = []
    for cls in ["1", "2", "3", "4"]:
        ds = dataset_creator(cls)
        ds.set_all_labels(0)
        datasets_neg.append(ds)

    dataset_neg = torch.utils.data.ConcatDataset(datasets_neg)

    # Combine all
    dataset = torch.utils.data.ConcatDataset([dataset_pos, dataset_neg])

    if with_transform:
        dataset.transform = get_transforms()

    dataset.num_classes = 2
    return dataset


def plot_dataset(my_dataset, savefig=None, show_classes=False):
    fig, axes = plt.subplots(3, 5, figsize=(15, 9))
    axes = axes.flatten()
    for i, ax in enumerate(axes):
        img, labels = my_dataset[i]
        ax.imshow(img.numpy().transpose(1, 2, 0))
        if show_classes:
            ax.set_title(f"Label: {labels}")
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    if savefig is not None:
        plt.savefig(savefig)
    plt.show()






#### new version

"""
datasets_lazy.py – identical public API, but the heavyweight dataset
builders now store config dicts instead of materialised images.
"""
import os
from pathlib import Path
import random
import yaml
import numpy as np
import torch
from torchvision import transforms
import matplotlib.pyplot as plt

try:
    from lcr.elements.elements.classes import Element, ElementImage
except ModuleNotFoundError:
    from elements.classes import Element, ElementImage


# ---------------------------------------------------------------------
# Helpers & transform cache
# ---------------------------------------------------------------------
AVG_STD_CACHE = {}

def get_avg_std(print_flag=False):
    base_path = Path(__file__).parent
    save_dir  = base_path / "normalization_stats"
    avg_p     = save_dir / "avg.npy"
    std_p     = save_dir / "std.npy"

    if avg_p.exists() and std_p.exists():
        if print_flag:
            print("Loading cached mean / std")
        return np.load(avg_p), np.load(std_p)

    # one-off computation (unchanged from your original code) …
    dataset   = get_base(with_transform=False)
    img_size  = dataset[0][0].shape[-1]

    avg = np.zeros((3, img_size, img_size))
    sq  = np.zeros_like(avg)

    for img, _ in dataset:
        img_np = img.numpy()
        avg += img_np
        sq  += img_np**2

    avg /= len(dataset)
    var  = (sq / len(dataset)) - avg**2
    std  = np.sqrt(var)

    avg = avg.mean(axis=(1, 2))
    std = std.mean(axis=(1, 2))

    save_dir.mkdir(exist_ok=True)
    np.save(avg_p, avg)
    np.save(std_p, std)

    if print_flag:
        print("Computed dataset statistics")
    return avg, std


def get_transforms(inception=False, print_flag=False):
    if "default" not in AVG_STD_CACHE:
        AVG_STD_CACHE["default"] = get_avg_std(print_flag=print_flag)
    avg, std = AVG_STD_CACHE["default"]

    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(232, antialias=True) if not inception else transforms.Resize(342),
        transforms.CenterCrop(224)            if not inception else transforms.CenterCrop(299),
        transforms.ToTensor(),
        transforms.Normalize(mean=avg, std=std),
    ])


# ---------------------------------------------------------------------
# Generic lazy dataset -------------------------------------------------
# ---------------------------------------------------------------------
class LazyElementDataset(torch.utils.data.Dataset):
    """
    Stores nothing but:
        – a list of element-config dicts per sample,
        – the placement seed,
        – its label.
    Rebuilds the ElementImage on demand.
    """
    def __init__(self, samples, img_size, transform):
        """
        samples : list[dict]  with keys  cfgs, loc_seed, label
        """
        self.samples   = samples
        self.img_size  = img_size
        self.transform = transform

    # ------------------------------------------------------------------
    def __len__(self):  return len(self.samples)

    def __getitem__(self, idx):
        info  = self.samples[idx]
        img   = ElementImage(
                    elements=[Element(**cfg) for cfg in info["cfgs"]],
                    size=self.img_size,
                    loc_seed=info["loc_seed"]
                ).img
        return self.transform(img), torch.tensor(info["label"])


# ---------------------------------------------------------------------
# Utility for element-config sampling (unchanged from your code)
# ---------------------------------------------------------------------
SEED_MAX = 2_000
def choose_element_configs_fixed_shape(n_total, n_target_shape, target_shape,
                                       allowed_shapes, allowed_colors,
                                       allowed_textures, seed,
                                       target_always_striped=False):
    rng = np.random.default_rng(seed)
    cfgs = []
    for i in range(n_total):
        if i < n_target_shape:
            shape = target_shape
        else:
            shape = rng.choice([s for s in allowed_shapes if s != target_shape])

        texture = ("stripes_diagonal"
                   if shape == target_shape and target_always_striped
                   else rng.choice(allowed_textures))

        cfgs.append(dict(
            size         = rng.integers(30, 45),
            shape        = shape,
            color        = rng.choice(allowed_colors),
            color_seed   = rng.integers(SEED_MAX),
            texture      = texture,
            texture_seed = rng.integers(SEED_MAX),
        ))
    rng.shuffle(cfgs)
    return cfgs


# ---------------------------------------------------------------------
# 1. Re-implemented count_shape_dataset  (5-way) -----------------------
# ---------------------------------------------------------------------
def count_shape_dataset(target_shape="square", n_per_class=100, img_size=224,
                        element_size=40, element_size_delta=5, print_flag=False,
                        target_always_striped=False, val=False, val_factor=0.4,
                        seed=42):
    """
    5-class dataset labelled by the *count* of target_shape in the image.
    Each sample reconstructed lazily from stored configs.
    """
    if val:
        n_per_class = int(n_per_class / val_factor)
        if print_flag:
            print(f"[val] n_per_class → {n_per_class}")

    allowed = {
        "shapes":   ["square", "circle", "triangle", "cross", "plus"],
        "colors":   ["red", "green", "blue", "yellow", "cyan", "magenta"],
        "textures": ["solid", "spots_polka", "stripes_diagonal",
                     "stripes_horizontal", "stripes_vertical"],
    }

    samples = []
    for num_targets in range(5):                 # 0 … 4 targets per image
        if print_flag:
            print(f"⧗ preparing class {num_targets}")

        elem_seed_base = seed + 1_000 + num_targets
        loc_seed_base  = seed + 2_000 + num_targets

        for i in range(n_per_class):
            elem_seed = elem_seed_base + i
            loc_seed  = loc_seed_base  + i
            cfgs      = choose_element_configs_fixed_shape(
                            n_total          = 4,
                            n_target_shape   = num_targets,
                            target_shape     = target_shape,
                            allowed_shapes   = allowed["shapes"],
                            allowed_colors   = allowed["colors"],
                            allowed_textures = allowed["textures"],
                            seed             = elem_seed,
                            target_always_striped = target_always_striped,
                        )
            samples.append(dict(cfgs=cfgs, loc_seed=loc_seed, label=num_targets))

    transform = get_transforms(print_flag=print_flag)
    ds        = LazyElementDataset(samples, img_size, transform)
    ds.num_classes = 5
    return ds


# ---------------------------------------------------------------------
# 2. Re-implemented single_shape_per_image_dataset (3-way) ------------
# ---------------------------------------------------------------------
def single_shape_per_image_dataset(n_per_class=150, img_size=224,
                                   texture_by_class=False, print_flag=False,
                                   seed=42, val=False, val_factor=0.4):
    """
    3-class dataset (square / circle / triangle).  Each image contains 1-4
    instances of *one* target shape + filler shapes to reach exactly 4 elements.
    """
    if val:
        n_per_class = int(n_per_class / val_factor)
        if print_flag:
            print(f"[val] n_per_class → {n_per_class}")

    shape_classes = ["square", "circle", "triangle"]
    filler_shapes = ["cross", "plus"]
    texture_map   = dict(square="stripes_diagonal",
                         circle="spots_polka",
                         triangle="solid")
    allowed = {
        "colors":   ["red", "green", "blue", "yellow", "cyan", "magenta"],
        "textures": ["solid", "spots_polka", "stripes_diagonal",
                     "stripes_horizontal", "stripes_vertical"],
    }

    rng_global = np.random.default_rng(seed)
    samples    = []

    for label, shape in enumerate(shape_classes):
        if print_flag:
            print(f"⧗ building class {label} ({shape})")

        for i in range(n_per_class):
            rng          = np.random.default_rng(rng_global.integers(2**31))
            num_target   = rng.integers(1, 5)
            num_fillers  = 4 - num_target

            cfgs = []
            # target elements
            for _ in range(num_target):
                cfgs.append(dict(
                    size         = rng.integers(30, 45),
                    shape        = shape,
                    color        = rng.choice(allowed["colors"]),
                    color_seed   = rng.integers(SEED_MAX),
                    texture      = (texture_map[shape] if texture_by_class
                                    else rng.choice(allowed["textures"])),
                    texture_seed = rng.integers(SEED_MAX),
                ))
            # filler elements
            for _ in range(num_fillers):
                filler_shape = rng.choice(filler_shapes)
                cfgs.append(dict(
                    size         = rng.integers(30, 45),
                    shape        = filler_shape,
                    color        = rng.choice(allowed["colors"]),
                    color_seed   = rng.integers(SEED_MAX),
                    texture      = rng.choice(allowed["textures"]),
                    texture_seed = rng.integers(SEED_MAX),
                ))
            rng.shuffle(cfgs)                    # avoid draw-order bias
            loc_seed = rng.integers(2**31)

            samples.append(dict(cfgs=cfgs, loc_seed=loc_seed, label=label))

    transform = get_transforms(print_flag=print_flag)
    ds        = LazyElementDataset(samples, img_size, transform)
    ds.num_classes = 3
    return ds


#if the file itself is called, visualize all datasets that the file can create
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Visualize datasets")
    parser.add_argument("--dataset", type=str, default="all", help="Dataset to visualize")
    args = parser.parse_args()

    if args.dataset == "all":
        datasets = [
            count_shape_dataset,
            # single_shape_per_image_dataset,
            # squares_dataset,
            # get_concept_squares,
        ]
        for dataset in datasets:
            ds = dataset(print_flag=True)
            print(f"Dataset: {dataset.__name__}")
            plot_binary_concept_dataset(ds, num_images=15)
    else:
        ds = globals()[args.dataset](print_flag=True)
        plot_binary_concept_dataset(ds, num_images=15)