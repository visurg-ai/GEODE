# Inference

Run the commands from the repository root with Python 3.10 and the
[model environment](../docs/reproduce.md#install).
Start with `python -m pip install -r requirements-model.txt` to install
the Python dependencies for inference and training. This file includes
`requirements.txt`, which is sufficient for the CPU mask-scoring tool.
Full GEODE also uses the DA3 installation and weights in the setup guide.

## Checkpoints

Full GEODE loads one decoder checkpoint and the shared positive-boundary
checkpoint from the [GEODE Hub repository](https://huggingface.co/XinyueCHEN/GEODE).

| Local path | Training target | Selected epoch (zero-based index) |
| --- | --- | --- |
| `checkpoints/geode-amodal.ckpt` | Full amodal mask (paper configuration) | 23 (24th epoch) |
| `checkpoints/geode-invisible.ckpt` | Occluded region | 23 (24th epoch) |
| `checkpoints/boundary.ckpt` | COCO-A positive boundary | 22 (23rd epoch) |

Download the paper decoder and boundary weights from the repository root.
If the Hub repository is private, run `hf auth login` with an account
that has access before downloading.

```bash
python -m pip install huggingface_hub
hf download XinyueCHEN/GEODE geode-amodal.ckpt boundary.ckpt --local-dir checkpoints
```

The [boundary training instructions](../docs/reproduce.md#train-the-positive-boundary-predictor)
describe how to train a predictor for a new run.

## Inputs

Provide an RGB image and one aligned, single-channel visible-mask PNG per
target. Use 0 for background and 255 for foreground. The inference command converts
binary 0/1 masks to 0/255 before conditioning. The output is an amodal
0/255 PNG on the original image grid with the visible pixels preserved.

## Run GEODE

Use `--variant geode` (the default) for the full model. GEODE draws three samples in one
batch at 256 × 256 with EMA, eight DDIM steps, guidance 3, and eta 0.
The supplied visible region is included in each of the three decoder
samples before aggregation. Both supervision choices yield amodal masks.

```bash
python -m scripts.predict --variant geode \
  --image scene.png --visible-mask visible.png \
  --checkpoint checkpoints/geode-amodal.ckpt \
  --boundary-checkpoint checkpoints/boundary.ckpt \
  --output outputs/amodal.png
```

To use the occluded-region-supervised decoder, download
`geode-invisible.ckpt` and replace the `--checkpoint` path in the command
above. The loader selects the supervision mode from either release filename.
For a checkpoint you train and save under a different filename, use
`--config` with the configuration saved by training. The default
`configs/geode.yaml` uses full-mask supervision.

## Aggregation

Let $p$ be the fraction of samples that vote for a pixel. The predicted
positive boundary $B^+$ uses probability ≥ 0.6 within three model-grid
pixels of the inner visible contour. Its support is
$q=\min(1,(d_V+2)/(d_{B^+}+2))$, where the distances are to the visible
mask and to $B^+$ on the model grid. An empty $B^+$ gives zero support.
Aggregation is followed by nearest-neighbor projection and restoration
of the original visible prompt.

| `--aggregation` | Rule | Retains pixels that satisfy |
| --- | --- | --- |
| `adaptive` (default) | Positive-boundary-gated aggregation | $p q > 0.5$ |
| `boundary_only` | Majority vote + fixed boundary gate | $p > 0.5$ and $q > 0.5$ |
| `vote` | Majority vote | $p > 0.5$ |

With `adaptive`, a two-of-three vote requires $q > 0.75$, while a
unanimous vote requires $q > 0.5$. The fixed boundary gate uses the same
$q > 0.5$ cutoff for both kinds of majority.

All three rules use the same GEODE decoder, visible-mask preprocessing,
and sampling settings. The decoder uses the predicted boundary in all
three cases. Use `--seed` to fix the sampling seed (default 42). The
`aggregate_masks` helper in [aggregation.py](aggregation.py) can apply
all three rules to the same saved decoder masks. Use the [benchmark commands](../docs/evaluation.md#evaluate-a-trained-geode-model)
to compare the rules over a dataset in one sampling pass per target.

Pass `--config` for a checkpoint trained with a custom model configuration.
See the [training guide](../docs/reproduce.md) for checkpoint preparation
and the [evaluation guide](../docs/evaluation.md#scoring-protocol) for
scoring predictions against annotated masks.
