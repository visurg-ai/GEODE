"""The released GEODE checkpoints and sampling protocol."""

from pathlib import Path
import random

import numpy as np
import torch
from omegaconf import OmegaConf

from scripts.aggregation import prepare_inputs
from scripts.sample_disentangled import infer_with_model, load_model_from_config


GEODE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "geode.yaml"
CHECKPOINT_TARGETS = {
    "geode-amodal.ckpt": "amodal",
    "geode-invisible.ckpt": "invisible",
    "geode.ckpt": "invisible",  # Filename used in the earlier release.
}
SAMPLER = {
    "scale": 3.0,
    "n_samples": 3,
    "ddim_steps": 8,
    "ddim_eta": 0.0,
    "h": 256,
    "w": 256,
    "use_ema": True,
    "use_segmentation_unet_mask": True,
    "seg_unet_input_mode": "ddim-latent",
    "mask_threshold": 0.5,
}


def load_geode(checkpoint, device, *, config_path=None, boundary_checkpoint=None, overrides=()):
    config = OmegaConf.load(config_path or GEODE_CONFIG)
    expected_target = CHECKPOINT_TARGETS.get(Path(checkpoint).name)
    if config_path is None and expected_target is not None:
        config.model.params.segmentation_unet_target_mode = expected_target
    if overrides:
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(overrides))
    params = config.model.params
    target = params.get("segmentation_unet_target_mode")
    if expected_target is not None and target != expected_target:
        raise ValueError(
            f"{Path(checkpoint).name} requires segmentation_unet_target_mode="
            f"{expected_target!r}, but the configuration sets {target!r}."
        )
    params.pop("ckpt_path", None)
    if boundary_checkpoint is not None:
        params.pred_bplus_ckpt = str(boundary_checkpoint)
    if (not params.get("segmentation_unet_enabled")
            or not params.get("segmentation_unet_pred_bplus_input")
            or params.get("segmentation_unet_input_mode") != "ddim-latent"
            or target not in ("amodal", "invisible")
            or params.get("segmentation_unet_stem_geom_source", "predicted_bplus") != "predicted_bplus"
            or not all(params.get("segmentation_unet_" + name)
                       for name in ("include_mv", "include_z_occ", "include_sigma"))):
        raise ValueError("Expected the GEODE mask decoder with predicted positive boundaries.")
    if not Path(params.get("pred_bplus_ckpt") or "").is_file():
        raise FileNotFoundError("Set --boundary-checkpoint to the GEODE boundary.ckpt file.")
    return load_model_from_config(config, str(checkpoint), device, strict=True)


@torch.no_grad()
def sample_geode(model, rgb, visible, device, seed):
    image, prompt = prepare_inputs(rgb, visible)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    _, samples, boundary = infer_with_model(model, image, prompt, device, return_bplus=True, **SAMPLER)
    # The benchmark restores the visible prompt on the model grid before voting.
    return np.stack(samples) | (prompt[None] > 0), boundary
