# Archived study reproduction and audit scope

## Split checks

The five reported settings were checked against the archived EviRefine
training and evaluation manifests. The check maps each photograph to its
original digital image and uses `(dataset, image_id)` and `(dataset, group_id)`
as the two identities. Group means the CheXpert patient identifier or the
available original-image identifier for VinDr. Camera cohort and photograph
filename do not define a new digital identity.

| Setting | Fitting records / groups | Evaluation records / groups | Original-image overlap | Group overlap |
|---|---:|---:|---:|---:|
| CXP → P70 | 3,088 / 265 | 456 / 102 | 0 | 0 |
| CXP → R80 | 3,088 / 265 | 187 / 60 | 0 | 0 |
| P70 → P70 | 1,018 / 219 | 456 / 102 | 0 | 0 |
| P70 → R80 | 1,018 / 219 | 187 / 60 | 0 | 0 |
| R80 → R80 | 327 / 116 | 187 / 60 | 0 | 0 |

A record here is a photograph–finding pair. These counts certify the
archived refinement partitions only. The historical geometry teacher uses
CheXlocalize validation annotations; CheXpert-derived P70 and R80 evaluation
photographs use CheXlocalize test images. Complete row-level manifests were
not independently reconciled here for the digital teacher, geometry student
or response adapter. This is not a full-chain independence certificate.
Unlabeled target adaptation by designated baselines is tracked separately
from fitting with references or labels.

With authorized manifests, run `python src/mechloc/audit_partitions.py splits.csv`.
Use columns `setting,role,dataset,image_id,group_id` and the setting names
`CXP-to-P70`, `CXP-to-R80`, `P70-to-P70`, `P70-to-R80`, `R80-to-R80`.
Roles are `digital_teacher`, `geo_student`, `resp_adapter`, `refiner`,
`evaluation`, and `unlabeled_target`. Include all fitting and model-selection
records for each relevant role. The command prints aggregate counts only;
missing roles are marked `not_audited`. A detected fitting/evaluation
intersection gives a nonzero exit status. A zero exit alone does not imply
that all roles were supplied. Individual identities, raw images and study
checkpoints are not redistributed here; see [data access](data.md).

## GeoDistill direct fine-tuning control

```bash
python src/mechloc/fit_geodistill_control.py --samples p70_samples.csv \
    --features p70_frozen_features.npz --initial distilled_eff.pt \
    --finding eff --seed 42 --out eff_direct.pt
```

Provide the full source manifest across findings to reproduce the study's
fold allocation, with `ds,key,finding,patient,gt,train`. The NPZ has
`sample_ids` as in the README and frozen raw final DenseNet `f_photo` tensors
in NCHW order. Supply the correct finding-specific features for the selected
head; when preparing a run for one finding, keep the other source records
for fold allocation. The `gt` column gives propagated photograph-space
boxes on the 224 grid. The initial state is the corresponding frozen
GeoDistill head; both `conv`/`fc` and the archived `d1`/`d2` naming are accepted.
Each fold restarts from that same head. Three within-source, group-preserving
folds select epochs using the quantized validation IoU every five epochs
(patience eight, cap 300); the median epoch is used for the final refit.
Training is full-batch Adam (`lr=0.01`, `weight_decay=0.001`) with the
minimum multi-reference `1 − GIoU + 0.25 × corner L1` loss and inverse
source/group/view-frequency weights within the selected finding.
The command saves the head and an epoch audit. The public CPU entry is
synthetically tested; it has not regenerated the archived GPU Table 3 scores.
Use only held-out records for scoring, and the original study inputs,
initialization and partition rules for manuscript comparisons.

## Historical CXP photograph-space support

The historical CXP training-pair cache stored `mask_p`; pass those original
masks as `support_photo` in the same row order as the corresponding CXP
features and teacher targets. They are training constraints, not inference
inputs. The historical procedure, if reconstructing from authorized data, is:

1. Convert the original photo to grayscale. On a bilinear 224×224 copy,
   detect the display region: resize to longest side 256, threshold at the
   mean of the 25th and 85th percentiles, close with a 5×5 kernel, and select
   the best foreground component of area at least 5% of the field. The score
   uses component area, rectangular fill, edge proximity, and an aspect
   ratio penalty outside [0.7, 2.2]. Map the box to 1024×1024, expand by 2%
   of the canvas and clip. If detection fails, use the full field.
2. Bilinearly resize the original grayscale photo to 1024×1024, min–max
   normalize, repeat to three channels, and apply ImageNet mean/std. Use the
   study's verified MedSAM checkpoint with three field-relative prompts
   `(0.02,0.03,0.50,0.85)`, `(0.50,0.03,0.98,0.85)`, and
   `(0.28,0.30,0.75,0.92)` in `(x0,y0,x1,y1)` order.
3. For each prompt use the first mask, threshold sigmoid at 0.5, resize
   the binary mask bilinearly to the detected field and threshold at half
   scale. Union the three masks, close with a 7×7 kernel, fill holes,
   remove components below 0.3% of field area, and paste into the 1024
   canvas. Bilinearly resize to 224 and threshold at half scale again.

This records the historical procedure; it does not establish identical
masks from an arbitrary checkpoint or package version. Exact CXP replay
requires the original keyed pair list, registration/teacher results and
support-mask cache, or independently validated regenerations of those items.
In particular, the archived CXP support mask is not interchangeable with the
P70/R80 digital rectangular prior, or with the separate MedSAM+CAM baseline.

## Descriptor compatibility

`legacy-float-v1` is the descriptor used by the archived recipe. Its region masks
compare a float64 normalized pixel grid against stored float32 box endpoints;
its pooling slices use the historical floor/ceil conversion. The resulting
extents can differ by a pixel from an exact integer half-open box. In the
456 P70-to-P70 holdout records, the extent differed for 361 response masks,
418 geometric masks and 34 geometric crops. These are extent counts, **not**
counts of changed predictions or estimates of an IoU effect.

`integer-half-open-v2` is the default for new evidence and refiner fitting.
Masks and pooling use the same integer half-open pixel coordinates. For the
archived recipe, pass `--descriptor-version legacy-float-v1` to both
`prepare_evidence.py` and `train_refiner.py`. Newly fitted checkpoints record
the version for `evaluate_thresholds.py` to follow automatically; checkpoints
without descriptor metadata are treated as v1.
A comparison using frozen weights should explicitly keep those weights and
normalization fixed and regenerate descriptors from the same photo/response
maps; it is a sensitivity diagnostic, separate from refitting with v2.
No v2 score has been substituted into a manuscript table.
