# Data placement

The raw dataset is **not committed** (≈270 MB, and the licence prohibits commercial redistribution).

**Dataset:** Human Activity Recognition Using Smartphones (UCI ML Repository, id 240)
<https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones>

## Option A — automatic (recommended)
Run the notebook. The data cell in §1 downloads
`https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip`
and extracts it here if `data/UCI HAR Dataset/` is missing.

## Option B — manual
1. Download the zip from the landing page above.
2. Unzip it; it contains `UCI HAR Dataset.zip`. Unzip that too.
3. Place the folder so the layout is:

```
data/
└── UCI HAR Dataset/
    ├── activity_labels.txt
    ├── features.txt            (not used: normalised on train+test by the authors → leakage risk)
    ├── train/
    │   ├── Inertial Signals/   (9 files × 7352 windows × 128 samples)  ← used
    │   ├── subject_train.txt   ← used
    │   └── y_train.txt         ← used
    └── test/                   (same structure, 2947 windows)
```

## Citation
D. Anguita, A. Ghio, L. Oneto, X. Parra and J. L. Reyes-Ortiz. *A Public Domain Dataset for Human Activity
Recognition Using Smartphones.* ESANN 2013, Bruges, Belgium.

---
**Note for this Stage-3 folder.** The notebook first looks for `../data/UCI HAR Dataset/` (the shared copy used by the
full project) and falls back to `stage3_demo/data/UCI HAR Dataset/`, downloading it there if neither exists. Either
layout works; nothing needs to be copied by hand.
