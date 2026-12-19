# Cohorts, registration and redistributed artifacts

## Digital sources

* **CheXpert Small** provides the finding-specific DenseNet-121 initializations.
* **CheXphoto** provides paired digital and smartphone photographs, used as the CXP cohort.
* **CheXlocalize** provides the expert localization annotations on the corresponding digital radiographs.
* **VinDr-CXR** provides a second digital source for the P70 and R80 photographs.

All four are obtained from their original providers under their access conditions. Requests
for the P70/R80 photographs are subject to approval, applicable data-use terms and
evidence that the requester is authorized to access the relevant source datasets.

## Collected photograph cohorts

* **P70** (HUAWEI Pura 70 Pro): 493 displayed images photographed from three viewpoints, 1,479 photographs.
* **R80** (REDMI K80): 204 displayed images photographed from two viewpoints, 408 photographs.

Each photograph is paired with its displayed digital image. SIFT-based correspondence and robust
homography estimation map digital annotations into a common 224 x 224 photograph coordinate
system. Registration quality and annotation eligibility define the analysis pools reported in
the paper (P70: 934 photographs, 321 grouping keys; R80: 400 photographs, 176 grouping keys).

## Reference boxes

P0 (CheXpert/CheXlocalize) masks and P1 (VinDr) boxes are propagated through the registered
homography and are therefore photograph-space *reference annotations*, not independent manual
drawings in photograph space. See Section 4.1 of the paper for the reference-agreement audit.

## What this repository redistributes

The public repository distributes code. Images, pair manifests, homographies, per-record
descriptors, predictions and study checkpoints are not included.

See [the reproduction audit](reproduction-audit.md) for aggregate partition
checks and the additional artifacts required for the matched-budget control
and the historical CXP training constraints.
