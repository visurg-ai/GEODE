# Evaluation

GEODE is evaluated on **COCO-A**, **BSDS-A**, and **KINS**. GEODE-Comp uses the completion model in the zero-shot setting. GEODE uses COCO-A supervision for the boundary predictor and mask decoder. BSDS-A and KINS serve as held-out transfer benchmarks for the full model.

## Evaluate a trained GEODE model

Run from the repository root with the [model environment](reproduce.md).
For the paper configuration, use `geode-amodal.ckpt` and `boundary.ckpt`
from the [checkpoint setup](../scripts/README.md#checkpoints).
`--aggregation adaptive` selects the paper's positive-boundary-gated
aggregation. The benchmark uses the same 0/255
conditioning mask, 256 × 256 input, EMA, eight DDIM steps, guidance 3, and
eta 0 as single-image inference.

```bash
python -m scripts.eval_coco_amodal \
  --annotation_json data/cocoa/amodal_annotations/COCO_amodal_test2014.json \
  --image_root data/cocoa/images/test2014 \
  --ckpt checkpoints/geode-amodal.ckpt --boundary-checkpoint checkpoints/boundary.ckpt \
  --aggregation adaptive --metrics_summary_json outputs/eval/cocoa.json
```

For BSDS-A, use the same command with `--dataset bsdsa` and the
BSDS-A annotation, image, and output paths. For KINS, use its evaluator.

```bash
python -m scripts.eval_kins_amodal \
  --annotation_json data/kins/update_test_2020.json \
  --image_root data/kins/testing/image_2 \
  --ckpt checkpoints/geode-amodal.ckpt --boundary-checkpoint checkpoints/boundary.ckpt \
  --aggregation adaptive --metrics_summary_json outputs/eval/kins.json
```

For an aggregation ablation, use `--compare_aggregations` to apply
`vote`, `boundary_only`, and `adaptive` to the same three samples. Use
`--sample_metrics_csv outputs/eval/instances.csv` to export the per-target
pixel intersections and unions. A short check can use `--limit 1`, which
selects one annotation record and evaluates its valid targets. Use
`--gpus 0,1` to distribute annotations over two GPUs.

To evaluate the occluded-region-supervised GEODE decoder, use
`--ckpt checkpoints/geode-invisible.ckpt` in the same commands. For a
custom-trained checkpoint, use its saved model config with `--config`.

Sampling uses a fixed seed for each annotation key. The default is
`42 + int(SHA256(key)[:8], 16) % (2**31 - 100)`. The paper
configuration draws fresh triplets on CUDA for all selected annotations.
The initial DDIM noise is drawn on the selected device, so a CPU run
uses different samples even with the same seed.

## Scoring protocol

The [GEODE inference command](../scripts/README.md#run-geode) exports
amodal PNGs for the same mask-scoring workflow below.

- **A-IoU** sums amodal intersections and unions over all valid target instances, then divides the sums. Each prediction includes the known visible region.
- **O-IoU** applies the same aggregation to the invisible regions. Subtract the visible region from the full masks and score the targets with a nonempty ground-truth invisible region.

The scorer uses the instance list you supply. For a comparison, keep the instance IDs and annotations fixed across methods and provide each method's prediction paths.

## 1. Export the masks

For each evaluated object, export its visible annotation, amodal annotation, and amodal prediction as single-channel PNGs. Use 0 for background and 255 for foreground. The three files must have the same dimensions at the original image resolution. The visible annotation must be nonempty and contained within the amodal annotation.

## 2. Build the instance manifest

Create `instances.json` as a JSON array with one record per target. Give each record a unique `id` and make file paths relative to the manifest. For example:

```text
evaluation/
├── instances.json
├── masks/
│   ├── scene_001_target_02_amodal.png
│   └── scene_001_target_02_visible.png
└── predictions/
    └── scene_001_target_02.png
```

```json
[
  {
    "id": "scene_001_target_02",
    "visible": "masks/scene_001_target_02_visible.png",
    "amodal": "masks/scene_001_target_02_amodal.png",
    "prediction": "predictions/scene_001_target_02.png"
  }
]
```

## 3. Compute the scores

Activate the environment from the [quick start](../README.md#quick-start). From the repository root, point the scorer to your manifest. Redirect the JSON output to keep a results file.

```bash
python tools/score_masks.py /path/to/evaluation/instances.json > scores.json
```

The JSON includes `instances`, `occluded_instances`, `amodal_iou`, and `invisible_iou`. Scores use a 0–100 scale. `invisible_iou` is `null` when the manifest has no occluded targets.

## Check the example

```bash
python tools/score_masks.py examples/mask_scoring/instances.json
```

```json
{
  "instances": 2,
  "occluded_instances": 1,
  "amodal_iou": 80.0,
  "invisible_iou": 50.0
}
```

The extra prediction on the unoccluded instance contributes to A-IoU. O-IoU uses the occluded instance only. See the [example manifest](../examples/mask_scoring/instances.json).

## Troubleshooting

| Scorer message | What to check |
| --- | --- |
| `Mask must be single-channel` | Export each mask as a grayscale PNG. |
| `Mask dimensions differ` | Match the visible, amodal, and prediction masks to the original image grid. |
| `Invalid visible annotation` | Check that the visible mask has foreground pixels and that all of them belong to the amodal annotation. |
| `Duplicate instance ID` | Give every target object a distinct `id`, including targets that share an image. |
