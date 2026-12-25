"""POC : l'identification à la IBEIS / HotSpotter, comparée au vérificateur actuel.

IBEIS (https://github.com/Erotemic/ibeis, Apache-2.0) compare une photo à tout le
catalogue en une fois, au lieu de comparer les photos deux à deux :

1. LNBNN : chaque point de la requête cherche ses K+1 plus proches voisins parmi
   TOUS les points du catalogue. Les K premiers votent pour leur photo avec le poids
   ``distance(K+1) - distance(voisin)``. Un motif banal (présent chez beaucoup
   d'animaux) pèse donc presque rien, un motif rare pèse beaucoup.
2. Vérification spatiale tolérante : chaque correspondance propose une transformation
   (position + échelle + orientation) ; on garde les points à moins de 10 % de la
   diagonale, d'échelle compatible (facteur 2) et d'orientation compatible (90°).
   Le vérificateur actuel exige 5 px sur 224, soit environ 2 %.
3. Score d'un individu : somme des votes sur toutes ses photos, chaque point de la
   requête ne votant qu'une fois.

Réimplémentation courte des étapes, avec les points SIFT d'OpenCV (aucune dépendance
nouvelle). ``--hesaff`` remplace les points et la vérification spatiale par ceux
d'IBEIS (``pip install pyhesaff vtool_ibeis vtool_ibeis_ext``).

Rien ici n'est utilisé par l'API.

Usage, depuis la racine de pan-py. ``--dataset`` contient les vraies recaptures,
déjà détourées (``<individu>/<image>``, une image par prise de vue). ``--draw N`` y
ajoute les animaux de docs/images comme animaux différents, avec une seule copie
par photo d'origine (les copies augmentées occuperaient les K voisins de LNBNN) :

    python poc/ibeis_hotspotter.py --dataset <dossier> --draw 0 [--ablations] [--hesaff]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.identification.straighten import straighten, strip_features  # noqa: E402
from app.identification.verifier import SalamanderVerifier  # noqa: E402

# Valeurs par défaut d'IBEIS (ibeis/algo/Config.py : NNConfig, SpatialVerifyConfig).
K = 4
XY_THRESH = 0.01  # fraction de la diagonale au carré : 0.1 x diagonale en distance
SCALE_THRESH = 2.0
ORI_THRESH = np.pi / 2
MIN_INLIERS = 7  # IBEIS affiche 4, mais son homographie en exige 7
CHIP_SIZE = 700  # plus grand côté (core_annots.py : dim_size)
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


@dataclass
class Features:
    """Points d'une photo : ``frames`` = x, y, échelle, angle (radians)."""

    frames: np.ndarray  # (N, 4)
    desc: np.ndarray  # (N, 128) float32, norme 1
    diag: float
    kpts: np.ndarray | None = None  # points affines pyhesaff (N, 6)


def _normalise(desc: np.ndarray) -> np.ndarray:
    d = desc.astype(np.float32)
    normed: np.ndarray = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
    return normed


def to_chip(image: Image.Image, size: int = CHIP_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Image agrandie à ``size`` et masque de l'animal (fond gris uni exclu)."""
    rgb = image.convert("RGB")
    s = size / max(rgb.size)
    rgb = rgb.resize((round(rgb.width * s), round(rgb.height * s)), Image.Resampling.LANCZOS)
    a = np.asarray(rgb)
    return a, np.abs(a.astype(np.int16) - 150).max(axis=2) > 25


def to_strip(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Corps redressé (straighten.py), agrandi à la même taille."""
    strip, mask = straighten(image)
    s = CHIP_SIZE / max(strip.shape[:2])
    size = (round(strip.shape[1] * s), round(strip.shape[0] * s))
    big = cv2.resize(strip, size, interpolation=cv2.INTER_CUBIC)
    return big, cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0


def _inside(xy: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Points sur la peau, hors contour (équivalent du poids « premier plan » d'IBEIS)."""
    k = 15
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    inner = cv2.erode(closed, np.ones((k, k), np.uint8)) > 0
    x = np.clip(xy[:, 0].round().astype(int), 0, mask.shape[1] - 1)
    y = np.clip(xy[:, 1].round().astype(int), 0, mask.shape[0] - 1)
    kept: np.ndarray = inner[y, x]
    return kept


def sift_features(rgb: np.ndarray, mask: np.ndarray) -> Features:
    kps, desc = cv2.SIFT_create().detectAndCompute(  # type: ignore[attr-defined]
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None
    )
    diag = float(np.hypot(*rgb.shape[:2]))
    if not kps:
        return Features(np.zeros((0, 4)), np.zeros((0, 128), np.float32), diag)
    frames = np.array([(p.pt[0], p.pt[1], p.size, np.deg2rad(p.angle)) for p in kps])
    keep = _inside(frames[:, :2], mask)
    return Features(frames[keep], _normalise(desc[keep]), diag)


def hesaff_features(rgb: np.ndarray, mask: np.ndarray, rotation_invariance: bool) -> Features:
    """Hessian-Affine + SIFT, le détecteur d'IBEIS."""
    import pyhesaff
    import vtool_ibeis as vt

    kpts, desc = pyhesaff.detect_feats_in_image(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), rotation_invariance=rotation_invariance
    )
    keep = _inside(kpts[:, :2], mask)
    kpts, desc = kpts[keep], desc[keep]
    frames = np.column_stack([kpts[:, :2], vt.get_scales(kpts), vt.get_oris(kpts)])
    return Features(frames, _normalise(desc), float(np.hypot(*rgb.shape[:2])), kpts)


def _angle_gap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    gap: np.ndarray = np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)
    return gap


def spatial_inliers(q: Features, d: Features, qi: np.ndarray, di: np.ndarray) -> np.ndarray:
    """Indices des correspondances compatibles avec la meilleure transformation."""
    none = np.zeros(0, dtype=int)
    if len(qi) < MIN_INLIERS:
        return none
    if q.kpts is not None and d.kpts is not None:
        import vtool_ibeis as vt

        found = vt.spatially_verify_kpts(
            q.kpts.astype(np.float64),
            d.kpts.astype(np.float64),
            np.column_stack([qi, di]),
            XY_THRESH,
            SCALE_THRESH,
            ORI_THRESH,
            d.diag**2,
            MIN_INLIERS,
            match_weights=np.ones(len(qi)),
        )
        return none if found is None else np.asarray(found[0])

    fq, fd = q.frames[qi], d.frames[di]
    ds, dang = fd[:, 2] / fq[:, 2], fd[:, 3] - fq[:, 3]
    limit = np.sqrt(XY_THRESH) * d.diag

    def agree(xy: np.ndarray, scale: np.ndarray, angle: np.ndarray) -> np.ndarray:
        ratio = scale / ds
        ok: np.ndarray = (
            (np.linalg.norm(xy - fd[:, :2], axis=1) < limit)
            & (np.maximum(ratio, 1 / ratio) < SCALE_THRESH)
            & (_angle_gap(angle, dang) < ORI_THRESH)
        )
        return ok

    # Une hypothèse de similitude par correspondance.
    best = np.zeros(len(qi), dtype=bool)
    ones = np.ones(len(qi))
    for i in range(len(qi)):
        c, s = ds[i] * np.cos(dang[i]), ds[i] * np.sin(dang[i])
        rot = np.array([[c, -s], [s, c]])
        xy = (fq[:, :2] - fq[i, :2]) @ rot.T + fd[i, :2]
        ok = agree(xy, ds[i] * ones, dang[i] * ones)
        if ok.sum() > best.sum():
            best = ok
    if best.sum() < MIN_INLIERS:
        return none
    # Affinage par homographie aux moindres carrés, comme refine_method='homog'.
    h, _ = cv2.findHomography(fq[best, :2], fd[best, :2], 0)
    if h is None:
        return none

    def project(p: np.ndarray) -> np.ndarray:
        out: np.ndarray = cv2.perspectiveTransform(p[None].astype(np.float64), h)[0]
        return out

    xy = project(fq[:, :2])
    tip = project(fq[:, :2] + np.column_stack([np.cos(fq[:, 3]), np.sin(fq[:, 3])]) * fq[:, 2:3])
    v = tip - xy
    scale = np.linalg.norm(v, axis=1) / fq[:, 2] + 1e-9
    refined = agree(xy, scale, np.arctan2(v[:, 1], v[:, 0]) - fq[:, 3])
    return np.nonzero(refined)[0]


def hotspotter_query(
    q: Features, db: list[Features], names: list[str], geometry: bool = True
) -> dict[str, float]:
    """Score LNBNN de chaque individu du catalogue (somme sur ses photos)."""
    owner = np.concatenate([np.full(len(d.desc), i) for i, d in enumerate(db)])
    local = np.concatenate([np.arange(len(d.desc)) for d in db])
    scores = dict.fromkeys(names, 0.0)
    if len(q.desc) == 0 or len(owner) <= K:
        return scores
    # Recherche exacte (IBEIS utilise FLANN, approché, pour de gros catalogues).
    dist2 = np.maximum(2 - 2 * q.desc @ np.vstack([d.desc for d in db]).T, 0)
    nn = np.argpartition(dist2, K, axis=1)[:, : K + 1]
    dist = np.sqrt(np.take_along_axis(dist2, nn, axis=1))
    order = np.argsort(dist, axis=1)
    nn, dist = np.take_along_axis(nn, order, axis=1), np.take_along_axis(dist, order, axis=1)
    weight = (dist[:, K:] - dist[:, :K]).ravel()
    qi, target = np.repeat(np.arange(len(nn)), K), nn[:, :K].ravel()

    votes: dict[str, dict[int, float]] = {n: {} for n in names}
    for i, d in enumerate(db):
        sel = np.nonzero(owner[target] == i)[0]
        good = sel[spatial_inliers(q, d, qi[sel], local[target[sel]])] if geometry else sel
        mine = votes[names[i]]
        for m in good:
            f = int(qi[m])
            mine[f] = max(mine.get(f, 0.0), float(weight[m]))
    return {n: sum(v.values()) for n, v in votes.items()}


def pairwise_inliers(q: Features, d: Features, tolerant: bool) -> float:
    """Ablation : appariement deux à deux actuel (test de Lowe), à la taille d'IBEIS.

    ``tolerant`` choisit la vérification spatiale d'IBEIS, sinon le RANSAC actuel
    (5 px sur 224, mis à l'échelle).
    """
    if len(q.desc) < 2 or len(d.desc) < 2:
        return 0.0
    dist = np.sqrt(np.maximum(2 - 2 * q.desc @ d.desc.T, 0))
    nn = np.argsort(dist, axis=1)[:, :2]
    two = np.take_along_axis(dist, nn, axis=1)
    qi = np.nonzero(two[:, 0] < 0.75 * two[:, 1])[0]
    di = nn[qi, 0]
    if tolerant:
        return float(len(spatial_inliers(q, d, qi, di)))
    if len(qi) < 4:
        return 0.0
    src, dst = q.frames[qi, :2].astype(np.float32), d.frames[di, :2].astype(np.float32)
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0 * CHIP_SIZE / 224)
    return 0.0 if mask is None else float(mask.sum())


# ---------------------------------------------------------------------------
# Comparaison
# ---------------------------------------------------------------------------
Scorer = Callable[[int, list[int]], dict[str, float]]


def current_scorers(images: list[Image.Image], names: list[str]) -> dict[str, Scorer]:
    verifier = SalamanderVerifier()
    sift = cv2.SIFT_create()  # type: ignore[attr-defined]
    base = [verifier._extract(im) for im in images]
    strips = [strip_features(im, sift) for im in images]

    def make(feats: list) -> Scorer:
        def score(q: int, db: list[int]) -> dict[str, float]:
            out: dict[str, float] = {}
            for j in db:
                inliers = float(verifier._match_score(feats[q], feats[j])[2])
                out[names[j]] = max(out.get(names[j], 0.0), inliers)
            return out

        return score

    return {"actuel_points": make(base), "actuel_redresse": make(strips)}


def hotspotter_scorers(
    images: list[Image.Image], names: list[str], hesaff: bool, ablations: bool
) -> dict[str, Scorer]:
    def make(feats: list[Features], geometry: bool = True) -> Scorer:
        return lambda q, db: hotspotter_query(
            feats[q], [feats[j] for j in db], [names[j] for j in db], geometry
        )

    def make_pairwise(feats: list[Features], tolerant: bool) -> Scorer:
        def score(q: int, db: list[int]) -> dict[str, float]:
            out: dict[str, float] = {}
            for j in db:
                s = pairwise_inliers(feats[q], feats[j], tolerant)
                out[names[j]] = max(out.get(names[j], 0.0), s)
            return out

        return score

    chips = [to_chip(im) for im in images]
    strips = []
    for im, chip in zip(images, chips, strict=True):
        try:
            strips.append(to_strip(im))
        except ValueError:  # pas de ligne médiane exploitable : photo telle quelle
            strips.append(chip)
    on_photo = [sift_features(*c) for c in chips]
    on_strip = [sift_features(*s) for s in strips]
    out = {"ibeis_photo": make(on_photo), "ibeis_redresse": make(on_strip)}
    if ablations:
        out["ablation_actuel_en_700px"] = make_pairwise(on_photo, tolerant=False)
        out["ablation_geometrie_seule"] = make_pairwise(on_photo, tolerant=True)
        out["ablation_lnbnn_seul"] = make(on_photo, geometry=False)
    if hesaff:
        out["ibeis_hesaff_photo"] = make([hesaff_features(*c, True) for c in chips])
        out["ibeis_hesaff_redresse"] = make([hesaff_features(*s, False) for s in strips])
    return out


def evaluate(names: list[str], score: Scorer) -> dict:
    """Recaptures une par une, face à des animaux différents.

    Pour chaque paire du même animal, le catalogue ne contient qu'UNE photo de lui :
    c'est la vraie situation d'une première recapture, et la somme par individu
    d'IBEIS n'avantage alors personne. Chaque photo interroge aussi un catalogue
    sans son animal, pour mesurer le plus haut score obtenu à tort.
    """
    false_max = {}
    pairs = []
    for q, name in enumerate(names):
        others = [j for j, n in enumerate(names) if n != name]
        false_max[q] = max(score(q, others).values())
        for t in (j for j, n in enumerate(names) if n == name and j != q):
            scores = score(q, [*others, t])
            true = scores.pop(name)
            pairs.append(
                {
                    "query": q,
                    "target": t,
                    "true": true,
                    "best_false": max(scores.values()),
                    "rank": 1 + sum(s >= true for s in scores.values()),
                }
            )
    ceiling = max(false_max.values())
    return {
        "pairs": pairs,
        "top1": sum(p["rank"] == 1 for p in pairs),
        "false_max_per_query": list(false_max.values()),
        "max_false": ceiling,
        "above_all_false": sum(p["true"] > ceiling for p in pairs),
    }


def docs_images(draw: int) -> list[tuple[str, Path]]:
    """Une copie tirée au sort par photo d'origine de docs/images.

    id6 et id18 contiennent chacun deux animaux (confirmé à l'œil) : on les sépare.
    """
    groups: dict[str, list[Path]] = {}
    root = Path(__file__).resolve().parent.parent / "docs" / "images"
    for p in sorted(p for p in root.glob("*/*") if p.suffix.lower() in IMAGE_EXTS):
        name = p.parent.name
        if (name == "id6" and "195609" in p.name) or (name == "id18" and "195505" in p.name):
            name += "b"
        groups.setdefault(name, []).append(p)
    return [(n, random.Random(f"{draw}{n}").choice(ps)) for n, ps in groups.items()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--draw", type=int, help="ajoute docs/images (tirage numéro N)")
    ap.add_argument("--hesaff", action="store_true")
    ap.add_argument("--ablations", action="store_true")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    found = sorted(p for p in args.dataset.glob("*/*") if p.suffix.lower() in IMAGE_EXTS)
    items = [(p.parent.name, p) for p in found]
    if args.draw is not None:
        items += docs_images(args.draw)
    names, paths = [n for n, _ in items], [p for _, p in items]
    images = [Image.open(p).convert("RGB") for p in paths]
    print(f"{len(paths)} photos, {len(set(names))} individus")

    scorers = current_scorers(images, names)
    scorers |= hotspotter_scorers(images, names, args.hesaff, args.ablations)
    results = {}
    for label, scorer in scorers.items():
        t0 = time.perf_counter()
        r = results[label] = evaluate(names, scorer)
        ms = 1000 * (time.perf_counter() - t0) / (len(names) + len(r["pairs"]))
        n = len(r["pairs"])
        print(
            f"\n{label} : 1er rang {r['top1']}/{n}, au-dessus de tous les faux "
            f"{r['above_all_false']}/{n} (faux max {r['max_false']:.2f}), {ms:.0f} ms/requête"
        )
        for p in r["pairs"]:
            q, t = paths[p["query"]], paths[p["target"]]
            print(
                f"  {q.parent.name}: {q.stem[:12]} -> {t.stem[:12]}  vrai {p['true']:6.2f}  "
                f"meilleur faux {p['best_false']:6.2f}  rang {p['rank']}"
            )
    if args.json:
        args.json.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
