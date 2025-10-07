from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Sequence, Tuple, Union, Optional
import warnings
import random
import os
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
from time import time

from config import (
    CONCEPT_IDS,
    PATHS_SEGMENTATION_ROTATED,
    PATH_IMG_ROTATED,
    PATH_HEALTHY,
    PATH_PIXEL_COUNTS,
    PATH_POS,
    PATH_NEG,
)
# -----------------------------------------------------------------------------------


# --------------------------------- I/O HELPERS -------------------------------------
def filename2id(filename: Union[str, os.PathLike]) -> str:
    """Return basename without extension."""
    if not isinstance(filename, (str, os.PathLike)):
        try:
            filename = str(filename)
        except Exception:
            raise ValueError(
                f"Filename is not a string and cannot be converted: {filename} ({type(filename)})"
            )
    return Path(str(filename)).stem


def _mask_path_for(concept_id: str, data_id: str) -> Path:
    if concept_id not in CONCEPT_IDS:
        raise ValueError(f"Concept ID '{concept_id}' not in CONCEPT_IDS: {CONCEPT_IDS}")
    if concept_id not in PATHS_SEGMENTATION_ROTATED:
        raise ValueError(f"No mask path configured for concept '{concept_id}'.")
    return Path(PATHS_SEGMENTATION_ROTATED[concept_id]) / f"{data_id}.png"


def retrieve_annotations_by_id(filename: str, concept_id: str) -> np.ndarray:
    """
    Open a binary mask for the given source filename and concept_id, return as uint8 {0,1}.
    """
    data_id = filename2id(filename)
    mask_path = _mask_path_for(concept_id, data_id)
    if not mask_path.exists():
        raise FileNotFoundError(f"Mask not found: {mask_path}")
    ann = Image.open(mask_path).convert("1")  # 1-bit binary
    arr = np.array(ann, dtype=np.uint8)
    return arr  # values are {0,1}
# -----------------------------------------------------------------------------------


# ------------------------------- COLOR MATCHING (optional) --------------------------
def get_average_color(image: Image.Image) -> Tuple[float, float, float]:
    """
    Average RGB color excluding pure black pixels.
    Returns (R, G, B) as floats.
    """
    arr = np.asarray(image)
    if arr.ndim == 2:
        # grayscale -> promote to 3 channels
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.shape[-1] > 3:
        arr = arr[..., :3]
    pixels = arr.reshape(-1, 3)
    mask = np.any(pixels != [0, 0, 0], axis=1)
    non_black = pixels[mask]
    if non_black.size == 0:
        return (0.0, 0.0, 0.0)
    mean_rgb = np.mean(non_black, axis=0)
    return tuple(mean_rgb.astype(float))  # type: ignore[return-value]


def save_average_colors(dir_path: str, out_csv_dir: str = "average_colors") -> Path:
    """
    Compute average colors for all images in dir_path and write CSV {R,G,B} indexed by filename.
    """
    in_dir = Path(dir_path)
    if not in_dir.exists():
        raise FileNotFoundError(f"Directory not found: {in_dir}")
    out_dir = Path(out_csv_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / f"{in_dir.name}.csv"

    filenames = [p.name for p in in_dir.iterdir() if p.is_file()]
    colors: List[Tuple[float, float, float]] = []
    for filename in tqdm(filenames, desc=f"Avg colors: {in_dir.name}"):
        with Image.open(in_dir / filename) as img:
            colors.append(get_average_color(img))

    df = pd.DataFrame(colors, index=filenames, columns=["R", "G", "B"])
    df.to_csv(save_path)
    return save_path


def get_close_color_topK(
    df1: pd.DataFrame, df2: pd.DataFrame, filename: str, k: int = 5, n: int = 2
) -> List[str]:
    """
    From df2, pick n filenames whose average color is among the k closest to df1[filename].
    """
    if filename not in df1.index:
        raise KeyError(f"{filename} not found in df1 index.")
    color1 = df1.loc[filename].values.astype(float)
    colors = df2.values.astype(float)
    distances = np.linalg.norm(colors - color1, axis=1)
    closest_idx = np.argpartition(distances, k)[:k]
    candidates = df2.index[closest_idx]
    if n > len(candidates):
        n = len(candidates)
    chosen = np.random.choice(candidates, n, replace=False).tolist()
    return chosen
# -----------------------------------------------------------------------------------


# --------------------------------- COMPOSITING -------------------------------------
def paste_annotations(
    source_img: Image.Image, target_img: Image.Image, annotation: np.ndarray
) -> Image.Image:
    """
    Paste from source_img to target_img using binary annotation as alpha.
    Assumes all sizes match; warns and skips if not.
    """
    # Size checks
    h, w = annotation.shape[:2]
    if (target_img.width, target_img.height) != (w, h) or (source_img.width, source_img.height) != (w, h):
        warnings.warn(
            "Size mismatch in paste_annotations: "
            f"mask={annotation.shape[::-1]}, "
            f"source={(source_img.width, source_img.height)}, "
            f"target={(target_img.width, target_img.height)}. Skipping this paste."
        )
        return target_img

    if annotation.dtype != np.uint8:
        annotation = annotation.astype(np.uint8)

    # RGBA conversion for alpha paste
    src = source_img.copy().convert("RGBA")
    dst = target_img.copy().convert("RGBA")

    alpha_mask = Image.fromarray(annotation * 255, mode="L")
    src.putalpha(alpha_mask)
    dst.paste(src, (0, 0), src)
    return dst.convert("RGB")


def show_concept(
    source_img: Image.Image,
    healthy_img: Image.Image,
    background_img: Image.Image,
    positive_concept: Image.Image,
    negative_concept: Image.Image,
    annotation: np.ndarray,
    annotation_source: Optional[np.ndarray] = None,
) -> None:
    """Visualization of source/masks and composites."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    axes[0, 0].imshow(source_img)
    axes[0, 0].set_title("Concept Source + Mask (single)", fontsize=12)
    if annotation_source is not None:
        overlay = annotation_source.astype(np.uint8)
        axes[0, 0].imshow(overlay, cmap="Reds", alpha=0.6, rasterized=True)
    axes[0, 0].axis("off")

    axes[0, 1].imshow(healthy_img)
    axes[0, 1].set_title("Healthy", fontsize=16)
    axes[0, 1].axis("off")

    axes[0, 2].imshow(background_img)
    axes[0, 2].set_title("Background", fontsize=16)
    axes[0, 2].axis("off")

    axes[1, 0].imshow(positive_concept)
    axes[1, 0].set_title("Positive Concept", fontsize=16)
    axes[1, 0].axis("off")

    axes[1, 1].imshow(negative_concept)
    axes[1, 1].set_title("Negative Concept", fontsize=16)
    axes[1, 1].axis("off")

    axes[1, 2].imshow(annotation, cmap="gray")
    axes[1, 2].set_title("Combined Mask", fontsize=16)
    axes[1, 2].axis("off")

    plt.tight_layout()
    plt.show()
# -----------------------------------------------------------------------------------


# ------------------------------ DATASET CURATION -----------------------------------
def _ensure_dir(p: Union[str, Path]) -> None:
    Path(p).mkdir(parents=True, exist_ok=True)


def get_pixel_counts() -> None:
    """Compute and cache pixel counts per mask for each concept."""
    _ensure_dir(PATH_PIXEL_COUNTS)
    for concept_id in CONCEPT_IDS:
        mask_root = Path(PATHS_SEGMENTATION_ROTATED.get(concept_id, ""))
        if not mask_root.exists():
            warnings.warn(f"Skipping pixel counts: mask root missing for '{concept_id}': {mask_root}")
            continue

        out_csv = Path(PATH_PIXEL_COUNTS) / f"{concept_id}.csv"
        if out_csv.exists():
            print(f"[pixel-counts] Skipping {concept_id} (cached).")
            continue

        filenames = [p.name for p in mask_root.iterdir() if p.is_file()]
        counts: List[int] = []
        for filename in tqdm(filenames, desc=f"Pixel counts: {concept_id}"):
            ann = retrieve_annotations_by_id(filename, concept_id)
            counts.append(int(np.sum(ann)))
        df = pd.DataFrame(counts, index=filenames, columns=["pixels"])
        df.to_csv(out_csv)


def get_threshold_for_fraction(fraction: float, concept_id: str) -> float:
    """
    Keep top `fraction` of masks by pixel count.
    Returns the cutoff (inclusive) using np.quantile at (1 - fraction).
    """
    csv_path = Path(PATH_PIXEL_COUNTS) / f"{concept_id}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Pixel count CSV missing for {concept_id}: {csv_path}")
    vals = pd.read_csv(csv_path, index_col=0)["pixels"].values.astype(float)
    cutoff = float(np.quantile(vals, 1.0 - fraction))
    # Sanity print
    passed = (vals >= cutoff).sum()
    print(f"[threshold] {concept_id}: cutoff={cutoff:.1f} keeps {passed}/{len(vals)} ({passed/len(vals):.2%})")
    return cutoff


def get_thresholds(fractions: Union[float, Sequence[float]], recompute: bool = False) -> pd.DataFrame:
    """
    Compute or load thresholds per concept. If `recompute` True, overwrite cache.
    """
    _ensure_dir(PATH_PIXEL_COUNTS)
    thresholds_csv = Path(PATH_PIXEL_COUNTS) / "thresholds.csv"

    if thresholds_csv.exists() and not recompute:
        print("[thresholds] Using cached thresholds.")
        return pd.read_csv(thresholds_csv, index_col=0)

    print("[thresholds] Calculating thresholds...")
    get_pixel_counts()

    if isinstance(fractions, (int, float)):
        fractions = [float(fractions)] * len(CONCEPT_IDS)

    thr = {}
    for concept_id, frac in zip(CONCEPT_IDS, fractions):
        thr[concept_id] = get_threshold_for_fraction(float(frac), concept_id)

    df = pd.DataFrame(thr, index=["threshold"])
    df.to_csv(thresholds_csv)
    return df
# -----------------------------------------------------------------------------------


# --------------------------------- SAMPLING ----------------------------------------
def _sample_n_masks(mult: Union[int, Tuple[int, int], Callable[[], int]]) -> int:
    """
    mult can be:
      • int   → always that many masks
      • tuple/list (low, high) → random.randint(low, high)
      • callable → called each time, must return int ≥ 1
    """
    if callable(mult):
        return max(1, int(mult()))
    if isinstance(mult, (tuple, list)) and len(mult) == 2:
        lo, hi = mult
        return random.randint(int(lo), int(hi))
    return max(1, int(mult))
# -----------------------------------------------------------------------------------


# --------------------------------- GENERATION --------------------------------------
def get_concept(
    concept_id: str,
    N: int = 3,
    candidates: Optional[List[str]] = None,
    show: int = 0,
    random_rerotate: int = 0,  # 0: none, 1: same angle pos/neg, 2: independent angles
    df_img: Optional[pd.DataFrame] = None,
    df_hlth: Optional[pd.DataFrame] = None,
    k: int = 0,
    mult: Union[int, Tuple[int, int], Callable[[], int]] = 1,
    continuous: bool = False,
    seed: Optional[int] = None,
) -> Tuple[List[Image.Image], List[Image.Image], List[int]]:
    """
    Build positive/negative concept images for a single concept_id.

    Returns:
        positives, negatives, pixel_counts
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    start_time = time()
    positives: List[Image.Image] = []
    negatives: List[Image.Image] = []
    pixel_counts: List[int] = []

    if candidates is None:
        # Default to all masks available for this concept
        mask_root = Path(PATHS_SEGMENTATION_ROTATED.get(concept_id, ""))
        if not mask_root.exists():
            raise FileNotFoundError(f"Mask root missing for '{concept_id}': {mask_root}")
        candidates = [p.name for p in mask_root.iterdir() if p.is_file()]

    healthy_files = [p.name for p in Path(PATH_HEALTHY).iterdir() if p.is_file()]
    if len(healthy_files) == 0:
        raise FileNotFoundError(f"No healthy images found in {PATH_HEALTHY}")

    total = N
    while N > 0:
        print(f"Generating {concept_id}: {(1 - N/total) * 100:.1f}% ", end="\r")

        # How many masks this sample?
        sample_size = _sample_n_masks(mult) if continuous else int(mult)
        if sample_size > len(candidates):
            raise ValueError(
                f"Not enough candidate masks to sample {sample_size} from {len(candidates)} for concept '{concept_id}'."
            )

        source_names = random.sample(candidates, sample_size)

        # Load and combine annotations
        try:
            annotations = [retrieve_annotations_by_id(src, concept_id) for src in source_names]
        except FileNotFoundError as e:
            warnings.warn(str(e) + " Skipping this sample.")
            continue

        # Ensure all masks same size; if not, warn and skip this sample
        mask_shapes = {ann.shape for ann in annotations}
        if len(mask_shapes) != 1:
            warnings.warn(f"Annotation size mismatch within sample: shapes={mask_shapes}. Skipping sample.")
            continue

        combined_annotation = np.maximum.reduce(annotations)
        pixel_counts.append(int(np.sum(combined_annotation)))

        # Pick healthy background(s)
        if df_img is None or df_hlth is None or k <= 0:
            target_name = random.choice(healthy_files)
        else:
            try:
                # match background color with first source image if available in df_img
                target_name = get_close_color_topK(df_img, df_hlth, source_names[0], k=k, n=1)[0]
            except Exception as e:
                warnings.warn(f"Color matching failed ({e}); falling back to random healthy background.")
                target_name = random.choice(healthy_files)

        # Open base background
        target_img_path = Path(PATH_HEALTHY) / target_name
        with Image.open(target_img_path) as base_bg:
            positive_img = base_bg.copy().convert("RGB")

        # Compose positive by pasting true sources through each mask
        for src_name, ann in zip(source_names, annotations):
            src_img_path = Path(PATH_IMG_ROTATED) / src_name
            if not src_img_path.exists():
                warnings.warn(f"Source image not found: {src_img_path}. Skipping this mask.")
                continue
            with Image.open(src_img_path) as src_img:
                positive_img = paste_annotations(src_img, positive_img, ann)

        # Compose negative by pasting healthy content through the same masks
        # Ensure we have exactly one healthy donor per mask and not equal to the background
        donor_pool = [f for f in healthy_files if f != target_name]
        if len(donor_pool) < len(annotations):
            warnings.warn(
                f"Not enough distinct healthy donors ({len(donor_pool)}) for {len(annotations)} masks; "
                "some donors may be reused."
            )
        donor_names = random.choices(donor_pool, k=len(annotations)) if len(donor_pool) == 0 \
            else random.sample(donor_pool, k=min(len(donor_pool), len(annotations)))
        # if donors < masks, pad by cycling
        while len(donor_names) < len(annotations):
            donor_names.append(random.choice(donor_pool) if donor_pool else target_name)

        negative_img = Image.open(target_img_path).convert("RGB")
        for donor_name, ann in zip(donor_names, annotations):
            donor_img_path = Path(PATH_HEALTHY) / donor_name
            with Image.open(donor_img_path) as donor_img:
                negative_img = paste_annotations(donor_img, negative_img, ann)

        # Optional rerotation
        if random_rerotate > 0:
            angle_pos = random.randint(0, 360)
            positive_img = positive_img.rotate(angle_pos)
            if random_rerotate == 2:
                angle_neg = random.randint(0, 360)
            else:
                angle_neg = angle_pos
            negative_img = negative_img.rotate(angle_neg)

        positives.append(positive_img)
        negatives.append(negative_img)

        if show > 0:
            # Use last source/mask for the overlay preview
            last_src = source_names[-1]
            with Image.open(Path(PATH_IMG_ROTATED) / last_src) as src_img, \
                 Image.open(Path(PATH_HEALTHY) / random.choice(healthy_files)) as healthy_img, \
                 Image.open(target_img_path) as bg_img:
                show_concept(
                    source_img=src_img,
                    healthy_img=healthy_img,
                    background_img=bg_img,
                    positive_concept=positive_img,
                    negative_concept=negative_img,
                    annotation=combined_annotation,
                    annotation_source=annotations[-1],
                )
            show -= 1

        N -= 1

    print(" " * 60, end="\r")
    print(f"--- Generation complete for {concept_id} in {time() - start_time:.1f} sec ---")
    return positives, negatives, pixel_counts
# -----------------------------------------------------------------------------------


# --------------------------------- PIPELINE ----------------------------------------
def generate_all_concepts(
    N: int = 200,
    k_colors: int = 0,
    show: int = 0,
    fractions: Union[float, Sequence[float]] = (0.05, 0.05, 0.05, 0.05, 0.5, 0.6),
    mult: Union[int, Tuple[int, int], Callable[[], int]] = 10,
    random_rerotate: int = 0,
    seed: Optional[int] = None,
) -> None:
    """
    Run generation for all concepts in CONCEPT_IDS.

    Notes:
      - Requires paths configured at the top of this file.
      - Saves PNGs to PATH_POS/PATH_NEG under concept subfolders and a pixel_counts.csv per concept.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    # Load or compute thresholds
    thresholds = get_thresholds(fractions=fractions, recompute=False)

    # Optional color matching CSVs (only if k_colors > 0)
    df_img = df_hlth = None
    if k_colors and k_colors > 0:
        try:
            img_csv = save_average_colors(PATH_IMG_ROTATED)
            hlth_csv = save_average_colors(PATH_HEALTHY)
            df_img = pd.read_csv(img_csv, index_col=0)
            df_hlth = pd.read_csv(hlth_csv, index_col=0)
        except Exception as e:
            warnings.warn(f"Average color computation failed ({e}); proceeding without color matching.")
            df_img = df_hlth = None
            k_colors = 0

    for concept_id in CONCEPT_IDS:
        mask_root = Path(PATHS_SEGMENTATION_ROTATED.get(concept_id, ""))
        if not mask_root.exists():
            warnings.warn(f"Skipping concept '{concept_id}': mask root missing: {mask_root}")
            continue

        threshold = float(thresholds.loc["threshold", concept_id])

        # Candidate masks above threshold
        pixel_counts_csv = Path(PATH_PIXEL_COUNTS) / f"{concept_id}.csv"
        if not pixel_counts_csv.exists():
            warnings.warn(f"Pixel counts CSV missing for {concept_id}; recomputing counts.")
            get_pixel_counts()
        counts_df = pd.read_csv(pixel_counts_csv, index_col=0)
        candidates = [fn for fn, row in counts_df.itertuples() if row > threshold]  # type: ignore[attr-defined]
        print(f"[{concept_id}] Candidates above threshold: {len(candidates)}")

        # Generate
        positives, negatives, counts = get_concept(
            concept_id=concept_id,
            N=N,
            candidates=candidates,
            show=show,
            random_rerotate=random_rerotate,
            df_img=df_img,
            df_hlth=df_hlth,
            k=k_colors,
            mult=mult,
            continuous=isinstance(mult, (tuple, list)) or callable(mult),
            seed=seed,
        )

        # Save
        pos_dir = Path(PATH_POS) / concept_id
        neg_dir = Path(PATH_NEG) / concept_id
        _ensure_dir(pos_dir)
        _ensure_dir(neg_dir)

        records = []
        for i, (pos, neg, px) in enumerate(zip(positives, negatives, counts)):
            fname = f"{i}.png"
            pos.save(pos_dir / fname)
            neg.save(neg_dir / fname)
            records.append({"filename": fname, "pixel_count": int(px)})

        pd.DataFrame(records).to_csv(pos_dir / "pixel_counts.csv", index=False)
        print(f"[{concept_id}] Saved {len(records)} samples to:\n  {pos_dir}\n  {neg_dir}")


def preview_concept(
    concept_id: str,
    mult: Union[int, Tuple[int, int], Callable[[], int]] = 3,
    k_colors: int = 0,
    seed: Optional[int] = 123,
) -> None:
    """
    Generate ONE positive/negative composite for `concept_id` and display it.
    - Uses your thresholding to pick stronger masks.
    - Set `mult` to an int (fixed masks per image) or a range tuple (e.g., (1, 8)).
    - Set `k_colors > 0` to enable average-color background matching.
    """
    # 1) Load thresholds (or compute if missing)
    thresholds = get_thresholds(fractions=0.05, recompute=False)
    if concept_id not in thresholds.columns:
        warnings.warn(f"No threshold available for {concept_id}. Make sure it's in CONCEPT_IDS.")
        return
    threshold = float(thresholds.loc["threshold", concept_id])

    # 2) Build candidate list above threshold
    pixel_counts_csv = Path(PATH_PIXEL_COUNTS) / f"{concept_id}.csv"
    if not pixel_counts_csv.exists():
        get_pixel_counts()
    counts_df = pd.read_csv(pixel_counts_csv, index_col=0)
    candidates = [fn for fn, row in counts_df.itertuples() if row > threshold]
    if not candidates:
        warnings.warn(f"No candidates above threshold for {concept_id}.")
        return

    # 3) Optional color matching setup
    df_img = df_hlth = None
    if k_colors and k_colors > 0:
        try:
            img_csv = save_average_colors(PATH_IMG_ROTATED)
            hlth_csv = save_average_colors(PATH_HEALTHY)
            df_img = pd.read_csv(img_csv, index_col=0)
            df_hlth = pd.read_csv(hlth_csv, index_col=0)
        except Exception as e:
            warnings.warn(f"Color matching disabled ({e}).")
            df_img = df_hlth = None
            k_colors = 0

    # 4) Generate a single sample and display (get_concept will call show_concept once)
    get_concept(
        concept_id=concept_id,
        N=1,
        candidates=candidates,
        show=1,                       # triggers show_concept internally
        random_rerotate=0,
        df_img=df_img,
        df_hlth=df_hlth,
        k=k_colors,
        mult=mult,
        continuous=isinstance(mult, (tuple, list)) or callable(mult),
        seed=seed,
    )


def preview_all_concepts(
    concepts: Sequence[str] = None,
    mult: Union[int, Tuple[int, int], Callable[[], int]] = 3,
    k_colors: int = 0,
    seed: Optional[int] = 123,
) -> None:
    """
    Loop over concepts and show one sample per concept.
    """
    concepts = concepts or CONCEPT_IDS
    print("Preparing thresholds/candidates once…")
    _ = get_thresholds(fractions=0.05, recompute=False)  # warm-up cache

    for cid in concepts:
        print(f"\n=== Preview: {cid} ===")
        try:
            preview_concept(cid, mult=mult, k_colors=k_colors, seed=seed)
        except Exception as e:
            warnings.warn(f"Preview for {cid} failed: {e}")



# ---------------------------------- MAIN ---------------------------------
if __name__ == "__main__":
    generate_all_concepts(
        N=10,
        k_colors=0,             # set >0 to enable color matching
        show=0,
        fractions=0.05,         # keep top 5% largest masks per concept
        mult=(1, 12),           # 1–12 masks per composite (continuous mode)
        random_rerotate=0,      # 0: no rerotating, 1: pos and neg in  same angle, 2: different angle
        seed=42,
    )

    # quick visualisation examples:
    # # one specific concept, fixed 5 masks per composite
    # preview_concept("SE", mult=5, k_colors=0, seed=42)

    # # one specific concept, 1–10 masks per composite (random)
    # preview_concept("EX", mult=(1, 10), k_colors=0, seed=7)

    # # show one example for every concept in CONCEPT_IDS
    # preview_all_concepts(mult=3, k_colors=0, seed=123)

    
