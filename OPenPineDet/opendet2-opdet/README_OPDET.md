# OPDet code package

This package is rebuilt from the original OpenDet2 codebase and adapted to the OPDet framework described in the supplied document.

## Added / modified modules
- `opendet2/modeling/backbone/eca.py`: ECA attention layer
- `opendet2/modeling/backbone/bnca_resnet.py`: BNCA ResNet-FPN backbone builder
- `opendet2/modeling/roi_heads/fast_rcnn.py`: `OPDetFastRCNNOutputLayers`, implementing DCL = ICL + Focal Loss
- `opendet2/data/build.py`: custom COCO category-id remapping for known/unknown handling
- `tools/train_opdet.py`: custom training entry for COCO-format datasets
- `configs/faster_rcnn_R_50_FPN_3x_opdet_doc.yaml`: default OPDet config aligned to the document

## Environment
Recommended baseline:
- Python 3.8+
- PyTorch compatible with Detectron2 v0.5
- Detectron2 v0.5

Install local package:
```bash
pip install -v -e .
```

## COCO-style training example
If your dead-tree class uses original COCO `category_id=1` and all other categories are treated as unknown during evaluation:

```bash
python tools/train_opdet.py \
  --num-gpus 1 \
  --config-file configs/faster_rcnn_R_50_FPN_3x_opdet_doc.yaml \
  --train-json /path/to/train.json \
  --train-image-root /path/to/images \
  --val-json /path/to/val.json \
  --val-image-root /path/to/images \
  --known-category-ids 1 \
  --num-known-classes 1 \
  --with-unknown
```

## Notes
1. `KNOWN_CATEGORY_IDS` remaps arbitrary dataset `category_id` values into contiguous known ids.
2. Training removes annotations outside `KNOWN_CATEGORY_IDS`.
3. Evaluation maps annotations outside `KNOWN_CATEGORY_IDS` to the explicit unknown class (`NUM_CLASSES - 1`).
4. The default config disables `UPLOSS` so that the training objective matches the document more closely: BNCA + DCL.
