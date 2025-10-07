# Concept Composites Generator

Generate synthetic **positive**/**negative** images by pasting pathology masks onto healthy backgrounds. 
Note that the current setup is based on the FGADR dataset, however the code can be adjusted for different datasets.
---

## Requirements 
(already covered if using the larger "lcr_regularization" repo)

- Python 3.9+
- Dependencies: `numpy`, `pandas`, `pillow`, `matplotlib`, `tqdm`
  ```bash
  pip install numpy pandas pillow matplotlib tqdm


For clarity, we provide the expected directory tree for the current setup:


## Running

First, set the correct file tree (example shown below)

Then as a preperation, we need properly aligned (rotated) images, therefore we first run 
```text
python rotate dataset.py
```

The main file then run as:
```text
python concept_creator.py
```
where the main function can be edited in file:

generate_all_concepts(
    N=200,                # samples per concept
    fractions=0.05,       # keep top 5% largest masks as candidates
    mult=(1, 12),         # number of masks per composite (range or int)
    k_colors=0,           # >0 enables background color-matching
    random_rerotate=0,    # 0 none, 1 same angle, 2 independent angles
    show=0,               # previews; use preview_* helpers instead
    seed=42,              # reproducible sampling
)

## Directory tree
Additionally, it is essential to have the correct path names in config.py, the expected file tree for the current setup is shown as follows:


```text
DATASET_PATH/
└─ rotated/
   ├─ images/
   │  ├─ 000001.png
   │  ├─ 000002.png
   │  └─ ...
   │
   ├─ HardExudate_Masks/          # for concept "HE"
   │  ├─ 000001.png               # binary mask (same size as images/000001.png)
   │  ├─ 000002.png
   │  └─ ...
   │
   ├─ Microaneurysms_Masks/       # for concept "MA"
   │  ├─ 000001.png
   │  └─ ...
   │
   ├─ SoftExudate_Masks/          # for concept "SE"
   │  ├─ 000001.png
   │  └─ ...
   │
   ├─ Hemohedge_Masks/            # for concept "EX"
   │  ├─ 000001.png
   │  └─ ...
   │
   ├─ IRMA_Masks/                 # for concept "IRMA"
   │  ├─ 000001.png
   │  └─ ...
   │
   └─ Neovascularization_Masks/   # for concept "NE"
      ├─ 000001.png
      └─ ...
```

And also for the RESULTS
```text
RESULTS_PATH/
├─ healthy_imgs/                  # user-curated healthy 'backgrounds' 
│  ├─ H001.png
│  ├─ H002.png
│  └─ ...
│
├─ pixel_counts/                  # directory will be created and filled upon first run
│  ├─ HE.csv                      
│  ├─ MA.csv
│  ├─ SE.csv
│  ├─ EX.csv
│  ├─ IRMA.csv
│  ├─ NE.csv
│  └─ thresholds.csv              # single-row "threshold" index, columns per concept
│
├─ concepts/                      # generated composites
│  ├─ positive/
│  │  ├─ HE/
│  │  │  ├─ 0.png
│  │  │  ├─ 1.png
│  │  │  ├─ ...
│  │  │  └─ pixel_counts.csv     # records: filename, pixel_count (combined mask pixels, overlap accounter for)
│  │  ├─ MA/
│  │  ├─ SE/
│  │  ├─ EX/
│  │  ├─ IRMA/
│  │  └─ NE/
│  │
│  └─ negative/
│     ├─ HE/
│     │  ├─ 0.png
│     │  ├─ 1.png
│     │  └─ ...
│     ├─ MA/
│     ├─ SE/
│     ├─ EX/
│     ├─ IRMA/
│     └─ NE/
│
└─ average_colors/                # (optional) created if k_colors>0 or you call save_average_colors()
   ├─ images.csv                  # average RGB per file in DATASET_PATH/rotated/images, black background ignored
   └─ healthy_imgs.csv            # average RGB per file in RESULTS_PATH/healthy_imgs, black background ignored

```