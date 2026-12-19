# EGRLoc: Evidence-Guided Geometric Refinement for Finding Localization in Photographed Chest Radiographs

EGRLoc predicts a finding-specific box in a photograph of a displayed chest radiograph. Its front ends share a frozen DenseNet-121.

| Stage | Role | Output |
|---|---|---|
| **GeoDistill** | Direct localization from final features | Geometric box `b_G` |
| **RespAlign** | Paired response distillation; late LayerCAM-style readout at inference | Response map `M` and decoded box `b_R` |
| **EviRefine** | Bounded correction using box agreement, response statistics and local appearance | Refined box |

This repository provides component implementations and entry points for prepared inputs. It does not ship the original data, cohort splits, fitted checkpoints, study caches or baseline training pipelines needed to regenerate all manuscript tables from raw images.

## Install and check

```bash
python -m pip install -r requirements.txt
python examples/synthetic_check.py
PYTHONPATH=src python -m unittest discover -s tests -v
```

For fixed CPU test dependencies, see [the environment notes](docs/environment.md) and inline comments in [requirements-reproduction.txt](requirements-reproduction.txt).

## GeoDistill

Run the two stages separately for each finding, using cached raw final features
from the matching frozen DenseNet and **source-training data only**:

```bash
python src/mechloc/train_geodistill.py teacher --data digital_train.npz \
    --out checkpoints/geometry_teacher.pt
python src/mechloc/train_geodistill.py student --data registered_train.npz \
    --teacher checkpoints/geometry_teacher.pt --out checkpoints/geometry_student.pt
```

- Both NPZ files contain `f_clean` `(N,C,H,W)` and `group` `(N,)` of Unicode
  grouping IDs (namespace IDs by digital source if needed). Supply a boolean
  `dev` vector for the historical train/dev split, or omit it for a seeded
  approximately 80/20 group split. The outer evaluation set must remain separate.
- Teacher NPZ: `boxes` `(N,4)` are normalized digital expert corners
  `(x0,y0,x1,y1)` with positive area and exclusive upper bounds.
- Student NPZ: `f_photo` matches `f_clean` row for row; `H` `(N,3,3)` maps
  digital pixels to photograph pixels on the 224 grid. Include only accepted
  registrations. The student starts from the teacher weights, then fits to the
  clipped axis-aligned enclosure of the four transported teacher corners.

Both stages use full-batch Adam with grouped early stopping. The validation
loss uses upright features; training pairs original and width-flipped cached
features with the corresponding original and reflected corner targets. The
entry point saves `GeoHead.state_dict()`; use `to_corners(head(features))` to
obtain predictions. It does not perform image registration, backbone fitting,
or cohort-specific cross-fitting; those partitions must be prepared separately.

## RespAlign

For attribution, use an evaluation-mode torchvision DenseNet. `spatial_attribution` folds the adapter into the logit readout and differentiates only from the late feature tap. It works with fully frozen parameters and under `torch.no_grad()`; it leaves parameter gradients untouched. `training_response` is the differentiable final-feature CAM used for distillation. `class_response` returns a diagnostic logit only.

```bash
python src/mechloc/train_respalign.py --cohort P70 --finding cardi \
    --pairs registered_train_pairs.npz --out checkpoints/cardio_adapter.pt
```

Run once for `cardi` and once for `eff`; reuse the effusion adapter for atelectasis and edema. The archive must contain **training pairs only**, in their training-cache order:

- `f_photo`, `f_clean`: matching `(N,C,H,W)` raw frozen `model.features` tensors, without the final torchvision forward-path ReLU; `classifier_weight` `(2,C)` and `classifier_bias` `(2,)` from the matching frozen two-class head. The positive class is index 1.
- `H`: `(N,3,3)` digital-to-photo homographies at 224×224. The trainer bilinearly warps teacher CAMs and uses nearest-neighbor transport for the digital rectangle support prior (P70/R80).
- `support_photo` is required for CXP: supply the historical photograph-space MedSAM support masks. It is not used for P70/R80.
- `teacher_prob` `(N,)` can preserve teacher scores computed before cache quantization; `teacher_cam` `(N,224,224)` can supply the original registered targets, including intentional zero teacher maps already present in the historical CXP cache. Use those prepared artifacts to reproduce the historical settings.

The objective uses 1.5× paired CAM MSE, positive-class probability MSE, outside-support activation and clean-CAM preservation. The 1.5 weight combines the historical upright (1.0) and reflected (0.5) CAM terms: the pointwise adapter and training CAM commute with horizontal feature flips, and jointly flipping the response and target preserves MSE. Training defaults to Adam, 40 epochs, batches of 32 and learning rate `1e-3`. The identity weight is 0 for cardiomegaly and 0.5 for effusion. The front-end training seed is fixed by default; the five-seed refinement protocol below does not refit the branches.

## EviRefine and threshold evaluation

```bash
python src/mechloc/prepare_evidence.py --samples evidence_train.csv \
    --maps training_maps.npz --out evidence_train.npz
python src/mechloc/train_refiner.py --samples evidence_train.csv \
    --features evidence_train.npz --out checkpoints/
python src/mechloc/evaluate_thresholds.py --samples heldout.csv \
    --maps heldout_maps.npz --checkpoint checkpoints/refiner_42.pt --out heldout_metrics.csv
```

The CSV uses `ds`, `finding`, `patient` (the grouping ID), `key` (photo ID), `gt` (JSON list of 224-grid pixel boxes with exclusive upper bounds), and `train` for fitting. The training archive uses `z` (87 raw descriptor values), `b_geo` and `b_resp` (normalized corner boxes). The evaluation archive uses `photo` (grayscale), `response` (frozen normalized inference map) and `b_geo`, in the archive’s `sample_ids` order. Use held-out records only for the scoring command. If the CSV includes `train`, the evaluator rejects training rows. Both entry points exclude and count records without a valid positive reference.

The refinement defaults are seeds 42, 7, 13, 17, 29; full-batch Adam; and three group-preserving folds for epoch selection. `--arm` selects `complete`, `without_appearance`, `without_response`, `without_region` or `constant_residual`. Train an independent checkpoint for each ablation. The training entry point masks raw descriptors before fitting their standardization; `EviRefine` also masks removed standardized slots at inference. The `without_response` arm keeps the standardized GeoDistill coordinates and the base-box appearance.

Both commands take keyed caches. Each NPZ contains `sample_ids`, an `(N,3)`
Unicode array in `ds, key, finding` order; every payload array follows the
order of those NPZ keys. The readers match the CSV and NPZ by exact text keys,
independent of file order, and reject missing, extra, blank or duplicate keys.
The CLI preserves leading zeros in textual CSV identifiers. Training also
requires `patient` and `train`; the evaluator requires `gt` and rejects `train`
rows if a split column is present. For downstream pandas reads of exported
scores, explicitly set identity columns to string dtype as well.

`prepare_evidence.py` decodes response boxes at 0.45 and quantizes GeoDistill
boxes on the 224-pixel grid before using the same descriptor extraction as
threshold evaluation. Its output records `grid_size=224` and defaults to
`descriptor_version=integer-half-open-v2`; training validates those fields and
that the box endpoints lie on the pixel grid. Region masks and pooling crops
use the same integer half-open coordinates. To reproduce historical features
and fitting, pass `--descriptor-version legacy-float-v1` to both preparation
and fitting. Evaluation follows the checkpoint's descriptor version; untagged
historical checkpoints use v1. Rebuild v2 evidence and refit EviRefine rather
than mixing v2 inputs with legacy weights or descriptor statistics. Unkeyed
archives must be rebuilt from verified per-row identities; do not attach CSV
keys to a cache of unknown order. Cache identity checks do not attest to how an
external cache was made.

The evaluator reruns response-box decoding, descriptor construction and refinement at each of the 19 decode thresholds (`0.05` to `0.95`). It reports per-photo fixed IoU, NCD and IoR at `0.45` plus O-IoU (maximum) and T-IoU (mean) over the sweep. IoU and IoR independently maximize overlap over valid reference boxes. NCD uses a highest-IoU reference, breaking ties by the smaller normalized center distance. `metrics.acc_curve` is a separate success curve over IoU decision thresholds for fixed predictions.

## Matched-reference-budget control and reproduction scope

`fit_geodistill_control.py` fits the Table 3 direct-GeoDistill control, starting
from the already distilled geometry head. It trains only the head on cached
frozen photograph features, using the same propagated-reference budget as
EviRefine. It does not use an evaluation fold for training or epoch selection.
See [historical protocol and required artifacts](docs/reproduction-audit.md)
for a command, the CXP support-mask recipe, the available split checks, and
how to reproduce the archived pixel-grid descriptor.

## Aggregation and intervals

For Table 1 and each Figure 8 setting, average per photograph within the grouping key, average grouping keys in each digital-source–finding cell, then average sources within each finding and take the four-finding macro mean. Figure 8 additionally averages settings equally. Tables 2 and 4 retain source–finding cell equal weighting (`weighting='cell'`). These are reporting conventions; the refinement training loss retains the study's cell weights.

Call `stats.aggregate` on a single setting/method/seed, with `key='patient'` if that column holds the grouping ID. Call `stats.paired_intervals` on one setting with `group='patient', photo='key'` to average seeds per photograph, match methods, and share bootstrap multiplicities across findings within each digital source. For Table 1, explicitly require all five seeds and all four findings. For example, concatenate both methods' per-photograph scores with `arm` and `seed` columns, then pass one setting:

```python
from mechloc.stats import aggregate, paired_intervals

# For a single method and seed:
mean_iou = aggregate(single_arm_seed, metric='iou45', key='patient')
# For both methods and all five seeds:
ci = paired_intervals(scores, ['iou45', 'o_iou', 't_iou', 'ncd', 'ior'],
                      full='EGRLoc', base='LayerCAM', group='patient', photo='key',
                      strict_pairs=True, expected_seeds=[42, 7, 13, 17, 29],
                      expected_findings=['cardi', 'eff', 'atel', 'ede'])
```

Each expected seed must occur exactly once per photograph–finding–arm, with finite scores before averaging. Use `full='MechLoc'` explicitly for archived tables with the old method label.

In exploratory partial data, the function warns about incomplete pairs and excludes unsupported cells consistently from point and interval; draws omitting an eligible cell are redrawn within that source.

## Data and license

See [data access and reference annotations](docs/data.md). Requests for the collected photographs are subject to authorization for the relevant source datasets and applicable provider terms. No research data or fitted checkpoints are redistributed in the public repository. The repository code is licensed under the [MIT License](LICENSE). This license does not grant rights to third-party datasets, photographs, or model weights.
