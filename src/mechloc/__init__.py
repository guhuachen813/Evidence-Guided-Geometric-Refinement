"""MechLoc: finding-conditioned localization in photographed chest radiographs.

Modules
-------
descriptor  87-value evidence descriptor and the 131-slot checkpoint layout
refiner     evidence-guided bounded box refinement (EviRefine)
geodistill  direct box head, teacher transport and distillation loss
respalign   low-rank response adapter, folding and spatial attribution
metrics     fixed-grid localization metrics
stats       aggregation and paired resampling
"""
