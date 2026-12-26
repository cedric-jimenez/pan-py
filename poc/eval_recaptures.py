"""Classement des candidats sur de vraies recaptures datées (AnimalCLEF, salamandres).

Pour chaque photo d'un animal vu à plusieurs dates, cherche le même animal parmi
toutes les autres photos, en excluant celles du même animal prises le même jour.
Compare l'ancien classement (strip_inliers) et le nouveau (spot_score).

Données (non fournies : redistribution interdite, usage non commercial), sans compte :
https://huggingface.co/datasets/BVRA/animal-clef-2026 (metadata.csv + images/SalamanderID2025)

    python poc/eval_recaptures.py --data <dossier contenant metadata.csv et images/>
"""

import argparse
import csv
import io
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.detection import SalamanderSegmenter  # noqa: E402
from app.identification.feature_store import PhotoFeatures  # noqa: E402
from app.identification.spots import spot_scores  # noqa: E402
from app.identification.straighten import analyse_strip  # noqa: E402
from app.identification.verifier import SalamanderVerifier, extract_sift_features  # noqa: E402

_segmenter: SalamanderSegmenter | None = None
_photos: list[PhotoFeatures] = []


def _jpeg(image: Image.Image, size: int) -> Image.Image:
    """Réduction + JPEG qualité 70, comme compressImage() dans Pan."""
    image = image.copy()
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=70)
    return Image.open(buf).convert("RGB")


def analyse(path: Path) -> PhotoFeatures | None:
    """Même chaîne que Pan : 600 px, détourage, 400 px, puis analyse.

    La photo détourée est gardée à côté de l'originale : relances bien plus rapides.
    """
    global _segmenter
    if _segmenter is None:
        _segmenter = SalamanderSegmenter()
    cached = path.with_suffix(".detouree.png")
    if not cached.exists():
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        found, data = _segmenter.segment(_jpeg(image, 600))
        if not found or data is None:
            return None
        _jpeg(data["segmented_image"], 400).save(cached)
    segmented = Image.open(cached).convert("RGB")
    sift = cv2.SIFT_create()
    strip, spots = analyse_strip(segmented, sift)
    return PhotoFeatures(extract_sift_features(segmented, sift), strip, spots)


def compare(q: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    results = SalamanderVerifier().verify_features_against_many(
        _photos[q].base,
        [p.base for p in _photos],
        query_strip=_photos[q].strip,
        candidate_strips=[p.strip for p in _photos],
    )
    inliers = np.zeros(len(_photos))
    is_same = np.zeros(len(_photos), bool)
    for r in results:
        i = r["candidate_index"]
        # tri de Pan : strip_inliers puis inliers
        inliers[i] = r["strip_inliers"] + r["inliers"] / 1000
        is_same[i] = r["is_same"]
    return inliers, np.array(spot_scores(_photos[q].spots, [p.spots for p in _photos])), is_same


def main() -> None:
    global _photos
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    with open(args.data / "metadata.csv") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["dataset"] == "SalamanderID2025"
            and r["split"] == "train"
            and r["orientation"] == "top"
        ]
    with Pool(args.workers, torch.set_num_threads, (1,)) as pool:
        found = pool.map(analyse, [args.data / r["path"] for r in rows], chunksize=8)
    rows = [r for r, p in zip(rows, found, strict=True) if p is not None]
    _photos = [p for p in found if p is not None]
    animal = np.array([r["identity"] for r in rows])
    day = np.array([r["date"][:10] for r in rows])
    dated = day != ""
    same = (animal[:, None] == animal) & (day[:, None] != day) & dated[:, None] & dated
    queries = np.flatnonzero(same.any(axis=1))
    print(f"{len(rows)} photos détourées sur {len(found)}, {len(queries)} recherches")

    with Pool(args.workers, torch.set_num_threads, (1,)) as pool:
        results = pool.map(compare, queries, chunksize=4)
    for name, col in (("strip_inliers", 0), ("spot_score", 1)):
        ranks, true_best, false_best = [], [], []
        for q, r in zip(queries, results, strict=True):
            scores, other = r[col], animal != animal[q]
            true_best.append(scores[same[q]].max())
            false_best.append(scores[other].max())
            ranks.append(1 + int((scores[other] >= true_best[-1]).sum()))
        top = {k: sum(r <= k for r in ranks) for k in (1, 5, 10)}
        print(f"{name:14} rang<=k : {top}")
        print("   vrai  (centiles 5/25/50) :", np.percentile(true_best, [5, 25, 50]).round(3))
        print(
            "   faux max (centiles 5/50/95/100) :",
            np.percentile(false_best, [5, 50, 95, 100]).round(3),
        )

    start = time.time()
    for q in queries[:20]:
        spot_scores(_photos[q].spots, [p.spots for p in _photos])
    ms = (time.time() - start) / 20 / len(_photos) * 1000
    print(f"spot_score : {ms:.2f} ms par comparaison")


if __name__ == "__main__":
    main()
