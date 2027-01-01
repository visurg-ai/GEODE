"""Three-sample mask aggregation for GEODE."""

import cv2
import numpy as np


GRID_SIZE = (256, 256)
BPLUS_THRESHOLD = 0.6
CONTOUR_RADIUS = 3
DISTANCE_TOLERANCE = 2.0


def _binary(mask, name):
    values = np.asarray(mask)
    if not np.all((values == 0) | (values == 1) | (values == 255)):
        raise ValueError(f"{name} must be a binary mask.")
    return values != 0


def _resize_mask(mask, shape):
    height, width = shape
    return cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) != 0


def prepare_inputs(rgb, visible):
    """Use the evaluation image resize and a 0/255 conditioning mask."""
    visible = _binary(visible, "Visible prompt")
    if (rgb.dtype != np.uint8 or visible.ndim != 2 or not visible.any()
            or rgb.shape != (*visible.shape, 3)):
        raise ValueError("Provide an RGB image and a nonempty, aligned visible mask.")
    image = cv2.resize(rgb, GRID_SIZE, interpolation=cv2.INTER_AREA)
    prompt = _resize_mask(visible, GRID_SIZE).astype(np.uint8) * 255
    return image, prompt


def _disk(radius):
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return (x * x + y * y <= radius * radius).astype(np.uint8)


def _distance(mask):
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)


def _boundary_support(visible, bplus):
    bplus = np.asarray(bplus)
    if bplus.shape != visible.shape:
        raise ValueError("The predicted positive boundary and decoder masks must share a grid.")
    if np.issubdtype(bplus.dtype, np.integer):
        bplus = _binary(bplus, "Positive boundary")
    if not np.isfinite(bplus).all() or bplus.min() < 0 or bplus.max() > 1:
        raise ValueError("Expected positive-boundary probabilities in [0, 1].")

    visible_u8 = visible.astype(np.uint8)
    inner = visible_u8 - cv2.erode(
        visible_u8, _disk(1), borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    band = cv2.dilate(inner, _disk(CONTOUR_RADIUS)) != 0
    positive = (bplus >= BPLUS_THRESHOLD) & band
    if not positive.any():
        return np.zeros(visible.shape, dtype=np.float32)
    return np.minimum(
        1.0, (_distance(visible) + DISTANCE_TOLERANCE) / (_distance(positive) + DISTANCE_TOLERANCE)
    )


def aggregate_masks(visible, samples, bplus, method="adaptive"):
    """Aggregate three decoder masks and restore the native visible mask."""
    visible = _binary(visible, "Visible prompt")
    samples = _binary(samples, "Samples")
    if visible.ndim != 2 or not visible.any():
        raise ValueError("Expected a nonempty two-dimensional visible mask.")
    if samples.ndim != 3 or samples.shape[0] != 3 or min(samples.shape[1:]) == 0:
        raise ValueError("Expected three decoder masks on the same nonempty grid.")

    vote_fraction = samples.mean(axis=0, dtype=np.float32)
    majority = vote_fraction > 0.5
    if method == "vote":
        kept = majority
    else:
        support = _boundary_support(_resize_mask(visible, vote_fraction.shape), bplus)
        if method == "boundary_only":
            kept = majority & (support > 0.5)
        elif method == "adaptive":
            kept = vote_fraction * support > 0.5
        else:
            raise ValueError(f"Unknown aggregation rule {method!r}.")
    # Restore the prompt after projecting the grid so mixed visible/hidden
    # cells must pass the same boundary rule for any newly added pixels.
    return visible | _resize_mask(kept, visible.shape)
