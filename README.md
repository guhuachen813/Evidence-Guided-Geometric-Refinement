# MechLoc — Geometry Distillation and Evidence-Guided Refinement for Localization in Photographed Chest Radiographs

Reference implementation of **MechLoc**, a finding-conditioned localization framework for
smartphone photographs of displayed chest radiographs. The method combines three stages on
frozen, finding-specific DenseNet-121 features:

| Stage | Role | Output |
|---|---|---|
| **GeoDistill** | explicit geometric hypothesis | box `b_G` predicted from the frozen final features |
| **RespAlign** | image-dependent spatial evidence | adapted readout, response map `M`, threshold box `b_R` |
| **EviRefine** | evidence-guided correction | bounded update of `b_G` using box agreement, regional responses and local appearance |

The repository contains the model, descriptor, loss, attribution, metric and resampling code
used for the reported experiments, together with the frozen aggregate result tables.

## Layout

```
src/mechloc/
  descriptor.py    87-value evidence descriptor, 131-slot checkpoint layout, ablation masks
  refiner.py       EviRefine head, bounded logit residual, compact-head conversion
  geodistill.py    box head, teacher corner transport, GIoU distillation loss
  respalign.py     low-rank adapter, readout folding, LayerCAM-style attribution
  metrics.py       fixed-grid quantisation, IoU, NCD, IoR, accuracy curve
  stats.py         key/cell aggregation and paired source-stratified bootstrap
  train_refiner.py training entry point for EviRefine
examples/
  synthetic_check.py   runs the components on synthetic tensors, no data required
results/               frozen aggregate tables from the reported evaluation
docs/data.md           cohorts, registration and what is redistributed
```

## Install and self-check

```bash
python -m pip install -r requirements.txt
python examples/synthetic_check.py
```

The self-check builds random inputs and verifies the descriptor size (87 active values in 131
slots), the parameter counts (EviRefine 2,260; compact 1,556; adapter 32,784; GeoDistill 16,468),
the bound of the residual update, the ablation masks, the readout-folding identity, and that a
compact head reproduces the full head bitwise.

## Training EviRefine

`src/mechloc/train_refiner.py` expects a prepared evidence table: a CSV of records
(`finding`, `patient`, `key`, `gt`, `train`) and an NPZ with the descriptor slots and the two
branch boxes. Both are produced by the data-preparation pipeline described in `docs/data.md`;
the imaging data itself is not redistributed here.

```bash
python src/mechloc/train_refiner.py \
    --samples evidence_train.csv --features evidence_train.npz --out checkpoints/
```

The protocol follows the paper: full-batch Adam (learning rate 0.01, weight decay 0.001), up to
300 epochs, early stopping every five epochs with patience 8, a three-fold median epoch count,
and seeds 42, 7 and 13.

## Results

`results/` holds the aggregate tables behind the reported numbers:

- `block_summary.csv` — five evaluation blocks, eight baselines and MechLoc, five metrics.
- `ablation_summary.csv`, `ablation_ci.csv` — evidence ablations and paired intervals.
- `efficiency.csv` — parameters, FLOPs and latency.

Per-photograph predictions and the imaging data are not included; they can be regenerated from
the public datasets and the acquisition protocol described in the paper.

## Data

CheXpert, CheXphoto, CheXlocalize and VinDr-CXR are available from their original providers
under their respective access conditions. The Pura 70 Pro and REDMI K80 photograph cohorts were
acquired for this study and are available from the authors on reasonable request. No patient
images or identifiers are redistributed in this repository.

## Citation

If you use this code, please cite the paper (bibliographic details to be completed upon
publication).

## License

Released for research use. A license file will be added before the public release; until then
the code is provided as-is for reviewing and reproducibility purposes.
