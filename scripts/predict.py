"""Predict an amodal mask from one aligned RGB image and visible-mask PNG."""

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("geode", "geode-comp")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--visible-mask", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", type=Path, required=True,
        help="GEODE weights (geode-amodal.ckpt or geode-invisible.ckpt) or a GEODE-Comp checkpoint.",
    )
    parser.add_argument("--boundary-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", type=str.lower, choices=VARIANTS, default="geode")
    parser.add_argument(
        "--aggregation", choices=("adaptive", "boundary_only", "vote"),
        help="Mask aggregation rule (default is adaptive for GEODE and vote for GEODE-Comp).",
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.variant == "geode":
        if args.boundary_checkpoint is None:
            parser.error("--boundary-checkpoint is required for GEODE")
        args.aggregation = args.aggregation or "adaptive"
    else:
        if args.aggregation not in (None, "vote"):
            parser.error("GEODE-Comp supports only --aggregation vote")
        args.aggregation = "vote"
    if args.output.suffix.lower() != ".png":
        parser.error("--output must be a PNG file")
    return args


def main():
    args = parse_args()

    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from PIL import Image

    from scripts.sample_disentangled import infer_with_model, load_model_from_config

    full_model = args.variant == "geode"
    if full_model:
        import cv2

        bgr = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Could not read RGB image {args.image}.")
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        with Image.open(args.image) as source:
            image = np.asarray(source.convert("RGB"))
    with Image.open(args.visible_mask) as source:
        mask_values = np.asarray(source.convert("L"))
    visible = mask_values > 0
    if image.shape[:2] != visible.shape or not visible.any():
        raise ValueError("Provide a nonempty visible mask aligned to the RGB image.")

    device = args.device
    if full_model:
        from scripts.aggregation import aggregate_masks
        from scripts.geode_inference import load_geode, sample_geode

        model = load_geode(
            args.checkpoint, device, config_path=args.config,
            boundary_checkpoint=args.boundary_checkpoint,
        )
        masks, boundary = sample_geode(model, image, mask_values, device, args.seed)
        mask = aggregate_masks(visible, masks, boundary, args.aggregation)
    else:
        from scripts.eval_coco_amodal import mask_from_rgb_completion, majority_vote

        image_in = np.asarray(Image.fromarray(image).resize((256, 256), Image.Resampling.BILINEAR))
        visible_in = np.asarray(
            Image.fromarray(visible.astype(np.uint8) * 255).resize((256, 256), Image.Resampling.NEAREST)
        )
        if not visible_in.any():
            raise ValueError("The visible mask is empty after resizing to 256 × 256.")

        config = OmegaConf.load(args.config or (ROOT / "configs" / "disentangled.yaml"))
        config.model.params.pop("ckpt_path", None)
        torch.manual_seed(args.seed)
        model = load_model_from_config(config, str(args.checkpoint), device)
        with torch.no_grad():
            rgb_samples, _ = infer_with_model(
                model, image_in, visible_in, device, scale=2.0, n_samples=3,
                ddim_steps=200, ddim_eta=1.0, use_ema=True,
            )
        masks = [mask_from_rgb_completion(rgb, visible_in, threshold=250) for rgb in rgb_samples]
        voted = Image.fromarray(majority_vote(masks).astype(np.uint8) * 255)
        height, width = visible.shape
        mask = (np.asarray(voted.resize((width, height), Image.Resampling.NEAREST)) > 0) | visible

    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255).save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
