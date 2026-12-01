Trained weights are saved here:

* `best_model.pt`          – best validation AUC (loaded by the web app and `scripts/predict.py`)
* `last_model.pt`          – last epoch, includes optimizer state (`--resume`)
* `pretrained_backbone.pt` – stage-1 frame-level ResNeXt50 (optional)
