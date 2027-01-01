# Reproduce GEODE

Run the commands from the repository root. The training configurations target
Linux, Python 3.10, PyTorch 2.6 and NVIDIA GPUs. The CPU mask-scoring example
uses the smaller `requirements.txt` environment. For training and model
inference, install `requirements-model.txt` once. It includes the scoring
dependencies through `-r requirements.txt`.

## Install

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-model.txt
```

Full GEODE uses frozen DA3 features. Install the DA3 revision used for the model
interface and apply the patch that defers imports for optional 3D exporters.

```bash
mkdir -p vendor
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git vendor/Depth-Anything-3
git -C vendor/Depth-Anything-3 checkout 41736238f5bced4debf3f2a12375d2466874866d
git -C vendor/Depth-Anything-3 apply "$PWD/patches/depth-anything-3-lazy-imports.patch"
python -m pip install -r requirements-model.txt -e vendor/Depth-Anything-3
```

DA3 loads `depth-anything/DA3MONO-LARGE` from Hugging Face by default. Set
`GEODE_DA3_MODEL` to the path to a local copy for offline use. The RGB
conditioner uses OpenAI CLIP ViT-L/14 and caches its weights on first use.
[DA3 weights](https://huggingface.co/depth-anything/DA3MONO-LARGE)

## Prepare data

- Download the official pix2gestalt occlusion pairs. Place their
  `occlusion/`, `whole/`, `whole_mask/`, and `visible_object_mask/`
  directories under `data/pix2gestalt_occlusions_release/`. Use
  `GEODE_P2G_ROOT` to point to a different location. The loader pairs images
  and masks by sample, uses the last 1% of the sorted release for validation,
  and supplies the full mask for SDF supervision. [Dataset download](https://github.com/cvlab-columbia/pix2gestalt#dataset)
- Put the COCO-A split JSON files under `data/cocoa/amodal_annotations/` and the
  matching COCO images under `data/cocoa/images/{train,val,test}2014/`.
  The config supports relocation through `GEODE_COCOA_ROOT`. The loader
  decodes the visible and amodal polygons, aligns them with the image,
  and constructs the positive-boundary and extent targets on load.
  [COCO-A loader](../ldm/data/cocoa_joint.py) · [Target generation](../ldm/experiment2/targets.py)
- For transfer evaluation, pass the BSDS-A split JSON and image directory to
  the COCO-A evaluator. Pass the KINS `update_test_2020.json` and
  `testing/image_2/` to the KINS evaluator. The evaluation commands below
  take the files directly.

Check the training inputs before starting each stage.

```bash
python -m scripts.check_data pix2gestalt --root data/pix2gestalt_occlusions_release
python -m scripts.check_data cocoa \
  --annotations data/cocoa/amodal_annotations/COCO_amodal_train2014.json \
  --images data/cocoa/images/train2014
```

## Train the completion model

Use the official five-epoch pix2gestalt checkpoint as initialization. Set its
path in the command. The model initializes the RGB and conditioning channels
from pix2gestalt and initializes the two SDF input slots to zero. Train for
ten epochs and select the checkpoint with the lowest EMA validation
diffusion loss. [Pix2Gestalt checkpoint download](https://github.com/cvlab-columbia/pix2gestalt#inference-and-weights)

```bash
python main.py --train --no-test --scale_lr false --seed 23 \
  --base configs/disentangled.yaml --logdir outputs/completion -- \
  model.params.ckpt_path=checkpoints/pix2gestalt.ckpt
```

## Train the positive-boundary predictor

```bash
python main.py --train --no-test --scale_lr false --seed 42 \
  --base configs/experiment2_geometry.yaml --logdir outputs/boundary
```

The config uses the COCO-A training and validation splits. Its checkpoint
selection uses the validation loss. Place the selected checkpoint at
`checkpoints/boundary.ckpt`, or set `GEODE_BOUNDARY_CHECKPOINT` to its path.

## Train the GEODE decoder

Use the completion checkpoint trained above as `checkpoints/geode-comp.ckpt`.
The paper configuration trains the decoder on COCO-A against the full amodal
mask using class-weighted binary cross-entropy and Dice loss. The completion
model and positive-boundary predictor stay frozen.

```bash
python main.py --train --no-test --scale_lr false --seed 42 \
  --base configs/geode.yaml --logdir outputs/geode -- \
  model.params.ckpt_path=checkpoints/geode-comp.ckpt
```

Select a decoder checkpoint using EMA validation invisible IoU. The
released `geode-amodal.ckpt` is from zero-based epoch 23 (the 24th epoch).
The original completion warm start used for this release has a 1 × 1 RGB
output convolution. To train from that checkpoint, set
`model.params.unet_config.params.pix2gestalt_head_warmstart=false` and
point `model.params.ckpt_path` to it. The completion recipe above uses 3 × 3.

To train the occluded-region-supervised decoder, set
`model.params.segmentation_unet_target_mode=invisible` as an additional
override after `--` and use a separate log directory. Its loss uses the
amodal annotation minus the visible annotation as the foreground target
and excludes visible pixels from supervision. The released
`geode-invisible.ckpt` is also from zero-based epoch 23.

Use the model config saved alongside a newly trained checkpoint as
`--config` for inference and evaluation. Use `--devices` and
`lightning.trainer.accumulate_grad_batches` to adapt the
GPU count while preserving the effective batch size. To continue a run with
its optimizer state, pass `--resume` with the run's last checkpoint.

## Evaluate

Use the [single-image inference commands](../scripts/README.md) or run the
[benchmark evaluation commands](evaluation.md) after training. The training
flag `--no-test` skips Lightning's post-training test loop, so evaluation
can use the selected checkpoint explicitly.
