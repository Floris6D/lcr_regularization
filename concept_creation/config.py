import os 

CONCEPT_IDS = ["HE", "MA", "SE", "EX", "IRMA", "NE"]
# Each -> folder containing binary mask PNGs named {image_id}.png
DATASET_PATH = r"...\FGADR-Seg-set_Release\Seg-set" #TODO: enter
RESULTS_PATH = r"...\concept_results" #TODO: enter
# Mapping from concept ID to subfolder name in DATASET_PATH
DIR_NAMES = {
    "HE": "HardExudate_Masks",
    "MA": "Microaneurysms_Masks",
    "SE": "SoftExudate_Masks",
    "EX": "Hemohedge_Masks",
    "IRMA": "IRMA_Masks",
    "NE": "Neovascularization_Masks",
}

PATHS_SEGMENTATION_ROTATED = {
    cid: os.path.join(DATASET_PATH, "rotated", dname)
    for cid, dname in DIR_NAMES.items()
}
# Aligned source images
PATH_IMG_ROTATED = os.path.join(DATASET_PATH, "rotated", "images")

# Healthy background images -- hand picked
PATH_HEALTHY = os.path.join(RESULTS_PATH, "healthy_imgs")

# Cache for pixel counts and thresholds
PATH_PIXEL_COUNTS = os.path.join(RESULTS_PATH, "pixel_counts")

# Output roots for positives/negatives
PATH_POS  = os.path.join(RESULTS_PATH, "concepts", "positive")
PATH_NEG = os.path.join(RESULTS_PATH, "concepts", "negative")