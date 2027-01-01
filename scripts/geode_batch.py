"""Paired GEODE benchmark evaluation with the public single-image sampler."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path

import cv2

from scripts.aggregation import aggregate_masks


GEODE_AGGREGATIONS = ("vote", "boundary_only", "adaptive")


def add_arguments(parser):
    parser.add_argument(
        "--aggregation", choices=(*GEODE_AGGREGATIONS, "best", "first"), default="vote",
        help="Use adaptive/boundary_only for GEODE, or vote/best/first for legacy evaluation.",
    )
    parser.add_argument(
        "--compare_aggregations", action="store_true",
        help="Evaluate vote, boundary_only and adaptive on the same three GEODE samples.",
    )
    parser.add_argument("--boundary-checkpoint", type=Path,
                        help="GEODE boundary weights (defaults to the path in the model config).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Base seed for per-target GEODE sampling.")


def use_geode_benchmark(args):
    return args.compare_aggregations or args.aggregation in ("adaptive", "boundary_only")


def validate_arguments(parser, args):
    if not use_geode_benchmark(args):
        if args.boundary_checkpoint is not None:
            parser.error("--boundary-checkpoint requires --compare_aggregations, adaptive or boundary_only")
        return
    incompatible = {
        "--mask_from_rgb": args.mask_from_rgb,
        "--da3_guidance": args.da3_guidance,
        "--seg_unet_on_input": getattr(args, "seg_unet_on_input", False),
        "--ignore_stuff": getattr(args, "ignore_stuff", False),
        "--skip_fully_visible": getattr(args, "skip_fully_visible", False),
        "--resume_state_dir": args.resume_state_dir,
    }
    active = [flag for flag, value in incompatible.items() if value]
    if active:
        parser.error("The GEODE benchmark keeps the full test cohort and fixed decoder settings. Remove "
                     + ", ".join(active))
    if args.eval_mode != "ema" or args.seg_unet_input_mode not in (None, "ddim-latent"):
        parser.error("The GEODE benchmark uses EMA and the ddim-latent decoder.")
    if args.compare_aggregations and args.aggregation not in GEODE_AGGREGATIONS:
        parser.error("--compare_aggregations compares the three GEODE aggregation rules.")
    if not 0 <= args.seed < 2**31 or args.start_index < 0 or args.limit < 0:
        parser.error("Use a seed in [0, 2**31) and nonnegative annotation offsets and limits.")


def _target_seed(key, base_seed):
    return base_seed + int(sha256(key.encode()).hexdigest()[:8], 16) % (2**31 - 100)


def _read_image(root, name):
    path = root / name
    if not path.is_file():
        path = root / Path(name).name
    if path.is_file():
        image = cv2.imread(str(path))
        if image is not None:
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return None


def _iter_targets(args, dataset, rank, workers):
    if dataset == "kins":
        from scripts.eval_kins_amodal import load_kins, segmentation_to_mask

        images, annotations = load_kins(args.annotation_json)
    else:
        from scripts.eval_coco_amodal import get_invisible_mask, get_visible_mask, load_cocoa, polygons_to_mask

        images, annotations = load_cocoa(args.annotation_json)

    fetch_image = lru_cache(maxsize=8)(_read_image)
    root = Path(args.image_root)
    stop = min(len(annotations), args.start_index + args.limit) if args.limit else len(annotations)
    for index in range(args.start_index + rank, stop, workers):
        ann = annotations[index]
        info = images.get(ann.get("image_id"))
        if not info:
            continue
        height, width = int(info.get("height", 0)), int(info.get("width", 0))
        if height <= 0 or width <= 0:
            continue
        rgb = fetch_image(root, info["file_name"])
        if rgb is None or rgb.shape[:2] != (height, width):
            continue

        if dataset == "kins":
            amodal = segmentation_to_mask(ann.get("a_segm", ann.get("segmentation")), height, width)
            visible = segmentation_to_mask(ann.get("i_segm", ann.get("inmodal_seg")), height, width)
            if amodal is not None and amodal.any() and visible is not None and visible.any():
                amodal, visible = amodal.astype(bool), visible.astype(bool)
                key = f"kins:{ann.get('id', index)}"
                yield index, 0, key, info["id"], rgb, visible, amodal, amodal & ~visible
        else:
            for region_index, region in enumerate(ann.get("regions", [])):
                amodal = polygons_to_mask(region.get("segmentation"), height, width)
                visible = get_visible_mask(region, height, width)
                if amodal is None or not amodal.any() or visible is None or not visible.any():
                    continue
                hidden = get_invisible_mask(region, height, width, amodal, visible).astype(bool)
                key = f"{dataset}:{index}:{info['id']}:{region_index}"
                yield index, region_index, key, info["id"], rgb, visible.astype(bool), amodal.astype(bool), hidden


def _evaluate_shard(job):
    import torch

    from scripts.geode_inference import load_geode, sample_geode

    args, dataset, modes, rank, workers, device = job
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    cv2.setNumThreads(1)
    model = load_geode(
        args.ckpt, device, config_path=args.config,
        boundary_checkpoint=args.boundary_checkpoint, overrides=args.config_overrides,
    )
    rows = []
    for index, region, key, image_id, rgb, visible, amodal, hidden in _iter_targets(args, dataset, rank, workers):
        seed = _target_seed(key, args.seed)
        samples, boundary = sample_geode(model, rgb, visible, device, seed)
        row = {
            "dataset": dataset, "annotation_index": index, "region_index": region, "key": key,
            "image": image_id, "seed": seed, "hidden_pixels": int(hidden.sum()),
        }
        for mode in modes:
            pred = aggregate_masks(visible, samples, boundary, mode)
            pred_hidden = pred & ~visible
            row.update({
                f"{mode}_orvis_a_inter": int((pred & amodal).sum()),
                f"{mode}_orvis_a_union": int((pred | amodal).sum()),
                f"{mode}_o_inter": int((pred_hidden & hidden).sum()),
                f"{mode}_o_union": int((pred_hidden | hidden).sum()),
            })
        rows.append(row)
        if args.log_every > 0 and len(rows) % args.log_every == 0:
            print(f"[rank {rank}] {len(rows):,} evaluated targets", flush=True)
    return rows


def summarize(rows, modes):
    occluded = [row for row in rows if row["hidden_pixels"] > 0]

    def micro_iou(prefix, subset):
        union = sum(row[prefix + "_union"] for row in subset)
        return 100.0 * sum(row[prefix + "_inter"] for row in subset) / union if union else None

    return {
        "instances": len(rows),
        "occluded_instances": len(occluded),
        "aggregations": {
            mode: {
                "a_iou": micro_iou(mode + "_orvis_a", rows),
                "o_iou": micro_iou(mode + "_o", occluded),
            }
            for mode in modes
        },
    }


def run(args: argparse.Namespace, dataset: str):
    from scripts.geode_inference import SAMPLER

    modes = GEODE_AGGREGATIONS if args.compare_aggregations else (args.aggregation,)
    devices = [f"cuda:{int(i)}" for i in args.gpus.split(",") if i.strip()] if args.device == "cuda" else [args.device]
    if not devices or len(devices) != len(set(devices)):
        raise ValueError("Provide at least one distinct GPU ID or use --device cpu.")
    jobs = [(args, dataset, modes, rank, len(devices), device) for rank, device in enumerate(devices)]
    if len(jobs) == 1:
        rows = _evaluate_shard(jobs[0])
    else:
        with ProcessPoolExecutor(max_workers=len(jobs), mp_context=get_context("spawn")) as pool:
            rows = [row for shard in pool.map(_evaluate_shard, jobs) for row in shard]

    rows.sort(key=lambda row: (row["annotation_index"], row["region_index"]))
    keys = [row["key"] for row in rows]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("The selected annotations must produce nonempty, uniquely identified targets.")
    result = summarize(rows, modes)
    result.update({
        "dataset": dataset,
        "seed_base": args.seed,
        "sampler": SAMPLER,
        "instance_sha256": sha256("\n".join(keys).encode()).hexdigest(),
    })
    if args.sample_metrics_csv:
        output = Path(args.sample_metrics_csv)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    rendered = json.dumps(result, indent=2)
    if args.metrics_summary_json:
        output = Path(args.metrics_summary_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n")
    print(rendered, flush=True)
