#
from __future__ import annotations

import os
import random
from collections import Counter
from pathlib import Path
from typing import Tuple, List

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image, UnidentifiedImageError
from torch.utils.data import  DataLoader, SubsetRandomSampler
import pickle

from collections import defaultdict
from torch.utils.data import SubsetRandomSampler

from collections import Counter
from torch.utils.data import WeightedRandomSampler

# ---------------------------------------------------------------------------
# Constants & helper
# ---------------------------------------------------------------------------
DIRNAME_DATA_STATS = "data_stats"  # sub‑folder where mean/std CSVs live
PRINTFLAG = False # set to True to enable print statements for debugging purposes


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Dataset statistics (mean/std) ---------------------------------------------
# ---------------------------------------------------------------------------

def _masked_mean_std(img: np.ndarray, tol: int = 7) -> Tuple[np.ndarray, np.ndarray]:
    """Compute mean/std ignoring near‑black background."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if not mask.any():  # edge‑case all black
        return np.zeros(3), np.ones(3)
    pixels = img[mask]
    return pixels.mean(axis=0) / 255.0, pixels.std(axis=0) / 255.0


def compute_dataset_stats(data_dir: str | Path, cache_file: str | Path | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (or load) per‑channel mean/std for normalization.

    * Ignores black background
    * Caches result to CSV (one row: mean_r, mean_g, mean_b, std_r, std_g, std_b)
    """
    data_dir = Path(data_dir)
    if cache_file is None:
        cache_file = data_dir / DIRNAME_DATA_STATS / "data_stats.csv"
    cache_file = Path(cache_file)
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    if cache_file.exists():
        if PRINTFLAG: print(f"[stats] Loading dataset statistics from {cache_file} …")
        df = pd.read_csv(cache_file)
        mean = df.loc[0, ["mean_r", "mean_g", "mean_b"]].values
        std = df.loc[0, ["std_r", "std_g", "std_b"]].values
        if PRINTFLAG: print(f"[stats] Loaded mean: {mean}, std: {std}")
        return mean, std

    if PRINTFLAG: print(f"[stats] Computing dataset statistics for {data_dir} …")
    imgs = sorted([p for p in data_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
    mean_sum = np.zeros(3)
    std_sum = np.zeros(3)
    for p in imgs:
        img = cv2.imread(str(p))
        if img is None:
            print(f"[Warning] Skipping unreadable image: {p}")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        m, s = _masked_mean_std(img)
        mean_sum += m
        std_sum += s
    mean = mean_sum / len(imgs)
    std = std_sum / len(imgs)

    df = pd.DataFrame([{"mean_r": mean[0], "mean_g": mean[1], "mean_b": mean[2],
                        "std_r": std[0], "std_g": std[1], "std_b": std[2]}])
    df.to_csv(cache_file, index=False)
    print(f"[stats] Saved to {cache_file}")
    if PRINTFLAG: print(f"[stats] Computed mean: {mean}, std: {std}")
    return mean, std


# ---------------------------------------------------------------------------
# Core dataset --------------------------------------------------------------
# ---------------------------------------------------------------------------

VALID_EXTS = {".png", ".jpg", ".jpeg"}

class CustomImageDataset(torch.utils.data.Dataset):
    

    def __init__(
        self,
        image_dir: str | Path,
        label_file: str | Path | None = None,
        transform: T.Compose | None = None,
        spurious_fraction: float = 0.0,
        spurious_stochastic: bool = True,
        experiment_type: str = "multi",
    ) -> None:
        super().__init__()
        self.image_dir = Path(image_dir)
        self.transform = transform
        if  spurious_fraction > 1:
            # Convert to float if given as int
            spurious_fraction = float(spurious_fraction / 100)
        self.spurious_fraction = spurious_fraction
        self._spurious_fraction = spurious_fraction  # keep original value
        self.spurious_stochastic = spurious_stochastic
        self.experiment_type = experiment_type

        # ------------------------------------------------------------------ #
        # 1) Scan all images *recursively*                                   #
        # ------------------------------------------------------------------ #
        self.image_files = sorted(
            [p for p in self.image_dir.iterdir() if p.suffix.lower() in VALID_EXTS]
        )
        assert self.image_files, f"No images with {VALID_EXTS} found in {self.image_dir}"

        # ------------------------------------------------------------------ #
        # 3) Load labels & reconcile stem-vs-name mismatch                   #
        # ------------------------------------------------------------------ #
        label_file = label_file or (self.image_dir / "labels.txt")
        self.labels = self._load_labels(label_file)          # {key -> int}
       
        # If keys have no extension, map them to the real filename
        # Build lookup: stem -> full name   e.g.  "e4e343eaae2a" -> "e4e343eaae2a.png"
        stem2name = {p.stem: p.name for p in self.image_files}
        fixed = {}
        for k, v in self.labels.items():
            fixed_key = stem2name.get(k, k)                  # use full name if possible
            fixed[fixed_key] = v
        self.labels = fixed
        self.num_classes = len(set(self.labels.values()))

        # ------------------------------------------------------------------ #
        # 4) Pre-select deterministic spurious images (unchanged)            #
        # ------------------------------------------------------------------ #
        if not self.spurious_stochastic and spurious_fraction > 0:
            self._deterministic_spurious = self._select_spurious_images()
        self.shapes = {
            0: "circle",
            1: "triangle",
            2: "square",
            3: "star",
            4: "cross"
        }
        self.colors = {
                0: (255, 0, 0),    # Red
                1: (0, 255, 0),    # Green
                2: (0, 0, 255),    # Blue
                3: (255, 255, 0),  # Yellow
                4: (255, 0, 255)   # Magenta
            }
        self.correlations_random = False
        
    # ---------------------------------------------------------------------
    # Internal helpers
    # ---------------------------------------------------------------------
    def _load_labels(self, label_file: str | Path) -> dict[str, int]:
        label_file = Path(label_file)
        if not label_file.exists():
            raise FileNotFoundError(f"Label file not found: {label_file}")

        if label_file.suffix == ".txt":
            df = pd.read_csv(label_file, sep=" ", header=None, names=["img", "label"])
        elif label_file.suffix == ".csv":
            df = pd.read_csv(label_file)  # let it infer headers
            # normalize column names
            df.columns = [col.strip().lower() for col in df.columns]
            if "filename" in df.columns:
                df = df.rename(columns={"filename": "img"})
            elif "id_code" in df.columns:
                df = df.rename(columns={"id_code": "img"})
            if "diagnosis" in df.columns:
                df = df.rename(columns={"diagnosis": "label"})
            if "img" not in df.columns or "label" not in df.columns:
                raise ValueError("CSV must contain 'img' and 'label' columns.")
        else:
            raise ValueError("Label file must be .txt or .csv")

        # --- Patch filenames without extension ---
        image_stem2name = {p.stem: p.name for p in self.image_files}
        patched = {}
        for row in df.itertuples(index=False):
            key = str(row.img)
            label = int(row.label)
            if self.experiment_type == "binary":
                label = 1 if label > 0 else 0

            # Try exact match first
            if key in image_stem2name.values():
                patched[key] = label
            # Else match by stem name
            elif key in image_stem2name:
                patched[image_stem2name[key]] = label

        return patched



    def _select_spurious_images(self) -> dict[int, set[str]]:
        groups: dict[int, List[str]] = {}
        for p in self.image_files:
            label = self.labels.get(p.name)
            if label is None:
                continue
            groups.setdefault(label, []).append(p.name)

        sel: dict[int, set[str]] = {}
        for cls, imgs in groups.items():
            k = int(len(imgs) * self.spurious_fraction)
            try:
                sel[cls] = set(random.sample(imgs, k))
            except ValueError as e:
                print(f"[spurious] Not enough images for class {cls}: {e}")
                print(f"[spurious] Available: {len(imgs)}, requested: {k}")
                print(f"[spurious] spur frac : {args.spurious_fraction} - type: {type(args.spurious_fraction)}")
                raise e

        return sel

    # ---------------------------------------------------------------------
    # Spurious feature drawing
    # ---------------------------------------------------------------------
    def _add_spurious(self, img: Image.Image, label: int) -> Image.Image:
        def draw_pentagon(center, radius):
            """Draws a pentagon centered at `center` with size `radius`."""
            num_points = 5
            angle = 2 * np.pi / num_points

            pts = []
            for i in range(num_points):
                x = int(center[0] + radius * np.cos(i * angle))
                y = int(center[1] + radius * np.sin(i * angle))
                pts.append((x, y))

            pts = np.array(pts, np.int32)
            return pts
        np_img = np.array(img)
        h, w = np_img.shape[:2]
        center = (w // 2, h // 2)
        radius = min(h, w) // 20
        if self.correlations_random:
            if self.experiment_type == "multiclass":
                label_options = list(self.labels.values())
                label_options.remove(label) 
                _label = random.choice(label_options)
            elif self.experiment_type == "binary":
                _label = 1 if label == 0 else 0 #flip label
        else:
            _label =label
        shape = self.shapes[_label]
        color = self.colors[_label]
        if shape == "circle":
            cv2.circle(np_img, center, radius, color, -1)
        elif shape == "triangle":
            pts = np.array([[center[0], center[1] - radius],
                            [center[0] - radius, center[1] + radius],
                            [center[0] + radius, center[1] + radius]], np.int32)
            cv2.fillPoly(np_img, [pts], color)
        elif shape == "square":
            cv2.rectangle(np_img, (center[0] - radius, center[1] - radius),
                          (center[0] + radius, center[1] + radius), color, -1)
        elif shape == "star":
            star_pts = draw_pentagon(center, radius)
            cv2.fillPoly(np_img, [star_pts], color)
        elif shape == "cross":
            t = radius // 2
            cv2.line(np_img, (center[0] - radius, center[1]), (center[0] + radius, center[1]), color, t)
            cv2.line(np_img, (center[0], center[1] - radius), (center[0], center[1] + radius), color, t)
        else:
            raise ValueError(f"Unknown shape: {shape}")
        return Image.fromarray(np_img)

    def turn_spurious_on(self):
        """Enable spurious feature injection."""
        self.spurious_fraction = self._spurious_fraction
    
    def turn_spurious_off(self):
        """Disable spurious feature injection."""
        self.spurious_fraction = 0.0

    def reverse_collerations(self):
        """Enable random correlations between spurious features and labels."""
        self.correlations_random = True
    
    def default_correlations(self):
        """Disable random correlations between spurious features and labels."""
        self.correlations_random = False
    # ---------------------------------------------------------------------
    # Dataset interface
    # ---------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.image_files)
    # ---------------------------------------------------------------------- #
    # __getitem__ is unchanged – it still uses p.name to fetch the label     #
    # ---------------------------------------------------------------------- #
    def __getitem__(self, idx: int):
        try:
            p = self.image_files[idx]
            label = self.labels.get(p.name)
            if label is None:
                raise ValueError(f"No label found for image: {p.name}")
            # now always hits
            img = Image.open(p).convert("RGB")

            # Inject spurious feature
            if self.spurious_fraction > 0:
                deterministic_hit = (
                    not self.spurious_stochastic
                    and p.name in self._deterministic_spurious.get(label, set())
                )
                stochastic_hit = self.spurious_stochastic and random.random() < self.spurious_fraction
                if deterministic_hit or stochastic_hit:
                    img = self._add_spurious(img, label)

            if self.transform:
                img = self.transform(img)
            return img, label
        except (FileNotFoundError, UnidentifiedImageError) as e:
            print(f"[WARNING] Skipping {p}: {e}")
            return None  # Signal to skip this sample
    # Utility helpers
    def get_name_and_label(self, idx: int):
        p = self.image_files[idx]
        return p.name, self.labels.get(p.name, -1)


# ---------------------------------------------------------------------------
# Transforms ----------------------------------------------------------------
# ---------------------------------------------------------------------------


def get_transforms(args, mean: np.ndarray | None = None, std: np.ndarray | None = None, test = False):
    from utils.global_vars import MODEL_DICT
    from torchvision.transforms import functional as TF
    img_size = MODEL_DICT[args.model_name].input_size

    neutral_rgb = [int(255 * c) for c in mean]  

    def replace_black_background(img):
        img_np = np.array(img)
        mask = ~(img_np <=0).all(axis=-1)
        img_np[~mask] = neutral_rgb
        return Image.fromarray(img_np.astype(np.uint8))
    transform_list = [T.Resize((img_size, img_size))]
    if not test:
        transform_list = [
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
        ]
    transform_list.extend([T.Lambda(replace_black_background)])
    if not test:
            transform_list.extend([T.RandomRotation(degrees=360, fill=tuple(neutral_rgb))])
        
    
    mean = mean if mean is not None else [0.5, 0.5, 0.5]
    std = std if std is not None else [0.5, 0.5, 0.5]
    transform_list.extend([
        T.ToTensor(),
        T.Normalize(mean, std)
    ])
    return T.Compose(transform_list)


def oversample_equal_classes(indices, labels):
    """
    indices: list of dataset indices (e.g. train_idx)
    labels: list of labels corresponding to those indices
    """
    class_to_indices = defaultdict(list)
    for idx in indices:
        class_to_indices[labels[idx]].append(idx)

    max_class_size = max(len(v) for v in class_to_indices.values())

    balanced_indices = []
    for cls, cls_indices in class_to_indices.items():
        reps = (max_class_size + len(cls_indices) - 1) // len(cls_indices)
        sampled = (cls_indices * reps)[:max_class_size]
        balanced_indices.extend(sampled)

    random.shuffle(balanced_indices)
    return SubsetRandomSampler(balanced_indices)



def make_weighted_sampler(indices, labels):
    """Balanced sampling *with replacement* and fixed epoch length."""
    y = [labels[i] for i in indices]
    class_counts = Counter(y)
    # weight = 1 / freq so that minority classes get higher probability
    weights = torch.DoubleTensor([1.0 / class_counts[labels[i]] for i in indices])
    # num_samples == epoch length
    return WeightedRandomSampler(weights, num_samples=len(indices), replacement=True)

def get_dataloaders(args, **kwargs):
    """Return train/val/test loaders with the *same* CLI args as before."""

    seed_everything(args.seed)
    if PRINTFLAG: 
        print(f"loadings datset from {args.data_dir} with labels {args.label_file}")
        print(f"current directory: {os.getcwd()}")
        #check if data_dir exists
        if not Path(args.data_dir).exists():
            raise FileNotFoundError(f"Data directory does not exist: {args.data_dir}")
        else:
            print(f"Data directory exists: {args.data_dir}")
            #print the full path instead of relative path
            print(f"Full path: {Path(args.data_dir).resolve()}")
    # 1) Obtain means/stds -----------------------------------------------
    if args.use_dataset_stats:
        mean, std = compute_dataset_stats(Path(args.data_dir) / "images")
    else:
        mean, std = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]

    # 2) Build base dataset ----------------------------------------------
    base_ds = CustomImageDataset(
        image_dir=Path(args.data_dir) / "images",
        label_file=args.label_file,
        transform=get_transforms(args, mean, std, test=True),
        spurious_fraction=args.spurious_fraction,
        spurious_stochastic=args.spurious_stochastic,
        experiment_type=args.experiment_type,
    )

    # 3) Train/val/test indices ------------------------------------------
    split_file = Path(args.data_dir) / f"split_indices_{args.train_ratio}-{args.val_ratio}.pkl"
    n = len(base_ds)
    if split_file.exists():
        with open(split_file, "rb") as f:
            train_idx, val_idx, test_idx = pickle.load(f)
        if PRINTFLAG: print("Loaded dataset splits from disk.")
    else:
        idxs = list(range(n))
        random.shuffle(idxs)
        n_train = int(args.train_ratio * n)
        n_val = int(args.val_ratio * n)
        train_idx = idxs[:n_train]
        val_idx = idxs[n_train : n_train + n_val]
        test_idx = idxs[n_train + n_val :]

        with open(split_file, "wb") as f:
            pickle.dump((train_idx, val_idx, test_idx), f)
        if PRINTFLAG: print("Created and saved new dataset splits.")

    train_sampler = SubsetRandomSampler(train_idx)
    val_sampler = SubsetRandomSampler(val_idx)
    test_sampler = SubsetRandomSampler(test_idx)

    # 4) Optional fair sampling using class weights ----------------------
    if args.fair_sampling:
        labels = [base_ds.labels[base_ds.image_files[i].name] for i in range(n)]
        train_sampler = make_weighted_sampler(train_idx, labels)
    

    # 5) Dataloaders ------------------------------------------------------
    

    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2**32  # Get the seed for this worker
        np.random.seed(worker_seed)
        random.seed(worker_seed)
    
    def safe_collate(batch):
        batch = list(filter(lambda x: x is not None, batch))
        if not batch:  # skip if everything was None
            return None
        return torch.utils.data.dataloader.default_collate(batch)


    loader_kw = dict(batch_size=args.batch_size, num_workers=4)
    train_loader = DataLoader(base_ds, sampler=train_sampler,  worker_init_fn=seed_worker, **loader_kw)
    val_loader = DataLoader(base_ds, sampler=val_sampler,  worker_init_fn=seed_worker, **loader_kw, shuffle=False)
    test_loader = DataLoader(base_ds, sampler=test_sampler, worker_init_fn=seed_worker,  **loader_kw, shuffle=False, collate_fn=safe_collate)
    if PRINTFLAG: print(f"Data sizes — train: {len(train_idx)}, val: {len(val_idx)}, test: {len(test_idx)}")
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--label_file", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--flip_prob", type=float, default=0.5)
    p.add_argument("--max_rotation_degree", type=int, default=180)
    p.add_argument("--use_rotation", action="store_true")
    p.add_argument("--use_dataset_stats", action="store_true")
    p.add_argument("--spurious_fraction", type=float, default=0.0)
    p.add_argument("--spurious_stochastic", action="store_true")
    p.add_argument("--train_ratio", type=float, default=0.75)
    p.add_argument("--val_ratio", type=float, default=0.15)
    p.add_argument("--fair_sampling", action="store_true")

    args = p.parse_args()
    if args.spurious_fraction > 1 :
        # Convert to float if given as int
        args.spurious_fraction = float(args.spurious_fraction/100)
    get_dataloaders(args)
