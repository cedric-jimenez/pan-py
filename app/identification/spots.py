"""Compare the yellow spot patterns of two straightened salamanders directly.

SIFT describes texture (skin folds, glare) as much as the spots, and that part
changes on every photo. Here only the spots are kept: threshold the yellow on the
straightened strip, blur the mask a little, then slide the query's pattern over the
candidate's and measure how well they overlap (normalised correlation). The pattern
is cut into short bands that may each shift a little, because straightening is never
exact, and several body lengths are tried, because fat or gravid animals stretch.

Measured on 302 searches for the same animal on ANOTHER date (AnimalCLEF fire
salamanders, 779 photos, see poc/ALGORITHM_CHANGELOG.md v7): it ranks the right
animal first far more often than the strip's SIFT inliers. Its values for different
animals overlap those for the same animal, so it only RANKS candidates for a human:
it must never drive is_same.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

_DOWNSCALE = 2  # spot maps are stored at half the strip resolution
_BLUR_SIGMA = 2.0  # strip pixels: tolerance to imprecise spot outlines
_MAX_ROWS = 168  # full strip height (14 half-widths x 24 px) at half resolution

# All in spot-map rows/columns.
_BAND_ROWS = 20
_BAND_STEP = 10
_LAST_BAND_END = 150  # below: tail, often cropped or bent
_SHIFT_ROWS = 20  # the whole pattern may slide this much along the body
_BAND_SLACK = 3  # ...and each band this much more on its own
_SHIFT_COLS = 4
_LENGTH_FACTORS = (0.82, 0.88, 0.94, 1.0, 1.06, 1.13, 1.21)

# Keeps nearly empty bands (no spots) from producing huge correlations.
_MIN_BAND_NORM = 0.7

EMPTY_SPOTS = np.zeros((0, 0), dtype=np.uint8)


def spot_map(strip: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Blurred mask of the yellow spots (uint8, half resolution), head at the top.

    ``strip`` and ``mask`` come from straighten(). Yellow is the b* channel of LAB,
    with an automatic (Otsu) threshold computed on the body only.
    """
    if not mask.any():
        return EMPTY_SPOTS
    yellow = cv2.cvtColor(strip, cv2.COLOR_RGB2LAB)[..., 2]
    threshold, _ = cv2.threshold(
        yellow[mask].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    spots = ((yellow > threshold) & mask).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    spots = cv2.morphologyEx(spots, cv2.MORPH_OPEN, kernel)
    spots = cv2.morphologyEx(spots, cv2.MORPH_CLOSE, kernel)
    if not spots.any():
        return EMPTY_SPOTS
    blurred = cv2.GaussianBlur(spots.astype(np.float32), (0, 0), _BLUR_SIGMA)
    h, w = spots.shape
    small = cv2.resize(
        blurred, (w // _DOWNSCALE, max(h // _DOWNSCALE, 1)), interpolation=cv2.INTER_AREA
    )
    out: np.ndarray = np.rint(small[:_MAX_ROWS] * 255).astype(np.uint8)
    return out


def spot_scores(query: np.ndarray, candidates: list[np.ndarray]) -> list[float]:
    """Similarity of the query's spot map to each candidate's (about 0 to 1).

    0 when either map is missing.
    """
    scores = [0.0] * len(candidates)
    usable = [i for i, c in enumerate(candidates) if c.size and c.shape[1:] == query.shape[1:]]
    if not query.size or not usable:
        return scores

    with torch.inference_mode():
        width = query.shape[1]
        band_area = _BAND_ROWS * width
        padded = np.zeros(
            (len(usable), 1, _MAX_ROWS + 2 * _SHIFT_ROWS, width + 2 * _SHIFT_COLS),
            dtype=np.float32,
        )
        for row, i in enumerate(usable):
            c = candidates[i]
            padded[row, 0, _SHIFT_ROWS : _SHIFT_ROWS + len(c), _SHIFT_COLS:-_SHIFT_COLS] = c
        images = torch.from_numpy(padded / 255)
        ones = torch.ones(1, 1, _BAND_ROWS, width)
        total = F.conv2d(images, ones)
        spread = F.conv2d(images**2, ones) - total**2 / band_area
        image_norm = spread.clamp(min=_MIN_BAND_NORM**2).sqrt()

        best = torch.full((len(usable),), -1.0)
        for factor in _LENGTH_FACTORS:
            rows = max(round(len(query) * factor), _BAND_ROWS)
            scaled = cv2.resize(query, (width, rows), interpolation=cv2.INTER_LINEAR)
            best = torch.maximum(best, _score_at_length(scaled, images, image_norm))

    for row, i in enumerate(usable):
        scores[i] = max(0.0, float(best[row]))
    return scores


def _score_at_length(
    query: np.ndarray, images: torch.Tensor, image_norm: torch.Tensor
) -> torch.Tensor:
    """Mean band correlation at the best common shift, for one query length."""
    pattern = torch.from_numpy(query.astype(np.float32) / 255)
    last = max(min(len(query), _LAST_BAND_END) - _BAND_ROWS, 0)
    starts = list(range(0, last + 1, _BAND_STEP))
    bands = torch.stack([pattern[s : s + _BAND_ROWS] for s in starts])[:, None]
    bands = bands - bands.mean(dim=(2, 3), keepdim=True)
    band_norm = bands.pow(2).sum(dim=(2, 3)).sqrt().clamp(min=_MIN_BAND_NORM)

    # (candidate, band, row, column) -> best column, then best row within the slack.
    corr = F.conv2d(images, bands) / (band_norm.view(1, -1, 1, 1) * image_norm)
    corr = F.max_pool1d(corr.amax(dim=3), 2 * _BAND_SLACK + 1, stride=1, padding=_BAND_SLACK)

    # Line the bands up on the same overall shift, then average them.
    summed = torch.zeros(len(images), 2 * _SHIFT_ROWS + 1)
    for band, start in enumerate(starts):
        window = corr[:, band, start : start + summed.shape[1]]
        summed[:, : window.shape[1]] += window
    return summed.amax(dim=1) / len(starts)
