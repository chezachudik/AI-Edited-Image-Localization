# Localizing AI-edited regions in photographs

Given a photo, predict a mask of the pixels that were edited by a generative model.
Score: 0.7 × mean IoU + 0.3 × mean recall.

A segmentation network predicts an edit probability per pixel; thresholds are tuned on a
held-out split, and a small full-resolution edge refiner (fed with JPEG block maps) re-predicts
the pixels near the predicted boundary.

## Contents

| Path | What it is |
|---|---|
| `src/` | Dataset, augmentation, models, losses, metric, training, threshold tuning, JPEG maps, edge refiner |
| `configs/` | Training configs (`base.yaml` holds the shared defaults) |
| `scripts/` | Splits, EDA, submission, checkpoint export, probability dumps, model comparison, local viewer |
| `notebooks/test.ipynb` | Runs a checkpoint on a folder of images and writes a submission CSV |
| `notebooks/cloud_train.ipynb` | Training on Colab/Kaggle |
| `splits/splits.csv` | Fixed train/validation split |
| `site/` | Small local page for browsing predictions (`scripts/serve_site.py`) |
| `tests/` | Unit tests (`pytest`) |

The dataset and trained weights are not in the repository (the model file is 128 MB).

## Running

Python 3.10, a CUDA GPU, and `pip install -r requirements.txt`.

```
python -m src.train --config configs/long_tversky_4050.yaml --data <dataset> --out outputs/run
python -m src.tune --checkpoint outputs/run/best.pth --data <dataset> --out outputs/run/tuned.json
python -m src.jpeg_maps --data <dataset> --out outputs/jpeg_maps
python scripts/dump_probs.py --checkpoint <model.pth> --data <dataset> --split val --out outputs/probs/val
python -m src.edge_refiner train --data <dataset> --maps outputs/jpeg_maps --out outputs/edge_refiner
python -m pytest
```

On our held-out split the segmentation model scores 0.9751 and 0.9781 with the edge refiner.
