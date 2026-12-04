# Cohorts, registration and redistributed artifacts

## Digital sources

* **CheXpert Small** provides the finding-specific DenseNet-121 initializations.
* **CheXphoto** provides paired digital and smartphone photographs, used as the CXP cohort.
* **CheXlocalize** provides the expert localization annotations on the corresponding digital radiographs.
* **VinDr-CXR** provides a second digital source for the P70 and P80 photographs.

All four are obtained from their original providers.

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
drawings in photograph space. A single-reader photograph-space reading of 150 items, reported in
the appendix of the paper, quantifies the agreement between the two.

## What this repository redistributes

Only code and aggregate result tables. The photographs, digital images, homographies, per-record
descriptors and per-photograph predictions are not included: they either belong to third-party
datasets with their own access conditions or contain acquisition material from the study
participants. The descriptors can be regenerated with the pipeline described in the paper and in
`src/mechloc/descriptor.py`.
