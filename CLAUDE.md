# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Is

A FastAPI microservice for salamander detection and individual identification, deployed on Railway. It implements a four-stage computer vision pipeline:

1. **Detect** (`POST /crop-salamander`) — YOLO bounding-box detection → rectangular crop
2. **Segment** (`POST /segment-salamander`) — YOLO-seg instance segmentation → mask-based crop with background replacement
3. **Embed** (`POST /embed`) — DINOv2 GeM-pooled patch tokens → 384-dim normalized vector for vector DB storage (coarse retrieval pre-filter)
4. **Verify** (`POST /verify`) — SIFT keypoints + RANSAC geometric verification of the spot pattern → `is_same`/`score`
   - `POST /verify-urls` — same scoring, candidates given as image URLs with a per-URL SIFT feature cache; this is what Pan's `/similar` calls (whole catalogue, not a top-K). Each result also carries `strip_inliers` (straightened-body match, see below)

## Commands

```bash
# Install all dependencies
pip install -r requirements.txt -r requirements-dev.txt
# or
make install-dev

# Run development server (auto-reload)
make run
# Equivalent: uvicorn app.main:app --reload --host 0.0.0.0 --port 8000 --log-config app/uvicorn_logging_config.json

# Format code
make format        # runs black + ruff --fix

# Lint (no auto-fix)
make lint          # runs ruff check + black --check

# Type check
make type-check    # runs mypy app/

# Run all checks
make check         # lint + type-check

# Run tests
make test                          # pytest tests/ -v
pytest tests/test_main.py::test_health_endpoint -v   # single test
make test-cov                      # with HTML coverage report

# Install pre-commit hooks
make pre-commit-install

# Regenerate openapi.yml from app routes
make generate-openapi
```

## Architecture

### App layout

```
app/
  main.py             # FastAPI app, endpoints, lifespan startup/shutdown
  models.py           # All Pydantic request/response models
  utils.py            # pil_to_base64 / base64_to_pil helpers
  detection/
    base.py           # YOLOModelBase (shared loading, inference, torch.load patch)
    config.py         # YOLOConfig dataclass (thresholds, mask_threshold, verbose)
    detector.py       # SalamanderDetector — wraps crop.pt
    segmenter.py      # SalamanderSegmenter — wraps segment.pt, applies cv2 mask
  identification/
    spots.py          # spot-pattern score (ranks candidates to verify)
    embedder.py       # SalamanderEmbedder — DINOv2 vits14, GeM pooling, _ResizePad
    verifier.py       # SalamanderVerifier — SIFT + RANSAC geometric matching, classify()
```

### Startup

`app/main.py` uses a `lifespan` async context manager to load all four model singletons at startup: `detector`, `segmenter`, `embedder`, `verifier`. These are module-level globals. All endpoints check `is_model_loaded()` and return HTTP 503 if a model is unavailable.

### YOLO model loading

`YOLOModelBase` (detection/base.py) monkey-patches `torch.load` during model loading to force `weights_only=False`, working around a PyTorch 2.6+ behavior change that breaks YOLO model deserialization.

- `SalamanderDetector` reads `YOLO_MODEL_PATH` env var (default: `models/crop.pt`)
- `SalamanderSegmenter` reads `YOLO_SEGMENT_MODEL_PATH` env var (default: `models/segment.pt`)

### Identification design (two stages)

**Retrieval (coarse, `/embed` + pgvector).** The embedder produces a 384-dim vector from DINOv2 **GeM-pooled patch tokens** (not the CLS token, which only captures species-level similarity — all fire salamanders score ~0.92). Stored in pgvector; the caller retrieves the top-K nearest as candidates.

**Verification (fine, `/verify`).** `SalamanderVerifier` matches the **geometry** of the yellow spot pattern with **SIFT keypoints + RANSAC**: detect SIFT on the resize-padded greyscale image, match with a Lowe ratio test (0.75), then `cv2.findHomography(..., RANSAC)` keeps only spatially consistent correspondences. Score = `inliers / min(#keypoints)`. Inliers are counted as *distinct* points: several query keypoints can match one candidate keypoint, and a collapsed homography would otherwise count each duplicate. Different individuals share almost no consistent keypoints, so this separates cleanly. Thresholds (calibrated on `docs/images/`, see `poc/ALGORITHM_CHANGELOG.md` v3/v4/v5): on the ratio score, ≥0.15 → high, ≥0.06 → medium, ≥0.05 → low, <0.05 → different/high. **The is_same decision is the medium band (0.06) AND an absolute inlier-count floor ≥ `DEFAULT_MIN_INLIERS` (12)** — the ratio alone is confounded by keypoint count and different individuals reach ratio ~0.07-0.10 by coincidence, yet their inlier *count* never exceeds ~10 while genuine re-captures score 24+; a pair that clears the ratio band with too few inliers is downgraded to `(is_same=False, "low")`. Pan's `bestExistingMatch` gates on `is_same`, so this is the knob that governs which matches surface. Benchmark end-to-end with `poc/eval_identification_e2e.py` (per-stage, ratio + inlier-floor sweeps). Known limit: ~2-year re-captures fall below the floor or are dropped at cosine retrieval (recall gap, separate from this precision fix).

This replaced a DINOv2 patch mutual-nearest-neighbor score (v1/v2) that captured generic appearance rather than individual spot geometry and produced many false positives. The verifier no longer needs DINOv2 (so `/verify` is fast and independent of the embedder warmup); DINOv2 is still used for `/embed` retrieval.

**Whole-catalogue verification (`/verify-urls`).** Pan's `/similar` no longer verifies only a cosine top-K (the DINOv2 embedding groups photos by session, so true matches from other dates fell out of the top 100). It sends the query and *all* candidate segmented-image URLs as JSON; `FeatureStore` (`app/identification/feature_store.py`) downloads each URL once (16 threads), extracts SIFT and keeps the features in memory (descriptors stored as uint8, lossless; no eviction, ~25 KB/photo). Pan's image URLs are immutable UUIDs, so entries never go stale. Measured: ~30 ms per never-seen image, ~1.3 ms per cached comparison (1,200 candidates ≈ 1.5 s). Only https URLs on `VERIFY_URL_ALLOWED_HOSTS` are fetched (no open proxy).

**Persistence (Railway bucket).** The service sleeps/restarts on demand, which empties memory. When `BUCKET` (+ `ENDPOINT`, `ACCESS_KEY_ID`, `SECRET_ACCESS_KEY`, `REGION` — Railway bucket variable references) is set, `BucketPersistence` stores the features (base + straightened strip) in 64 shard files `sift-features/v3-224px-strip24/shard-NN.npz` (URL → shard by sha256). At start-up all shards are reloaded in a background thread while the models load (searches wait for it, max 30 s); after a search only shards that gained photos are rewritten (single background writer). A bucket error never breaks the API: it degrades to memory-only. **Bump the `v3` prefix in `feature_store.py` whenever SIFT, straightening or spot-map extraction changes** (params, resize geometry) so stale features aren't reused.

**Straightened strips — candidates to verify (`app/identification/straighten.py`).** A salamander curves differently on every photo, while RANSAC assumes one rigid transform, so long-gap re-captures in another pose score few inliers. `straighten()` unbends the segmented animal along its trunk midline (legs/tail tip removed by an opening sized on body width before skeletonizing; head = wider end; scale normalised on the trunk half-width, 24 px/unit; keeps head + trunk, 14 half-widths) and `strip_features()` runs SIFT on that strip, body interior only (no outline). `verify_features_against_many(..., query_strip, candidate_strips)` adds `strip_inliers` to each result. **It never changes `is_same`**: on the labelled set it does not lift long-gap pairs over the inlier floor, but ranks true matches much higher (16 queries vs 172 candidates: top-1 6→8, top-5 8→12; Titine Nov-2025 → 2024: rank 57→2). Pan shows the top candidates by `strip_inliers` as "Candidats à vérifier" for a human to confirm. `strip_features` never raises: a straightening failure only empties the strip, the base features survive. Tested and rejected for this: bigger SIFT working size (worse), DISK+LightGlue (matches silhouettes, ~50 s/query), yellow-only keypoints (too few).

**Spot patterns — the ranking signal for candidates (`app/identification/spots.py`).** `spot_map()` keeps only the yellow spots of the straightened strip (LAB b* + Otsu), stored at half resolution in the feature cache; `spot_scores()` slides the query's pattern over each candidate's (normalised correlation, short bands that may each shift a little, 7 body lengths). `/verify-urls` returns it as `spot_score`, and Pan ranks "Candidats à vérifier" with it. **It never changes `is_same`**: scores of different animals overlap true ones. Measured on 302 dated re-captures (`poc/eval_recaptures.py`, 779 photos): right animal first 177→237, in the top 5 202→256 vs `strip_inliers`. SuperPoint+LightGlue on the same spot maps ranks no better (75 vs 73 of 99), is ~12x slower, and SuperPoint's licence forbids commercial use. ~1 ms per comparison on CPU.

### Environment variables

| Variable | Default | Description |
|---|---|---|
| `YOLO_MODEL_PATH` | `models/crop.pt` | YOLO detection model |
| `YOLO_SEGMENT_MODEL_PATH` | `models/segment.pt` | YOLO-seg model |
| `ALLOWED_ORIGINS` | `*` | Comma-separated CORS origins |
| `VERIFY_URL_ALLOWED_HOSTS` | `.r2.dev` | Comma-separated host suffixes `/verify-urls` may download from (https only) |
| `BUCKET`, `ENDPOINT`, `ACCESS_KEY_ID`, `SECRET_ACCESS_KEY`, `REGION` | unset | Railway bucket for the persisted SIFT feature cache (unset → memory-only). AWS SDK names (`AWS_S3_BUCKET_NAME`, `AWS_ENDPOINT_URL`, `AWS_ACCESS_KEY_ID`, …) also work |
| `BUCKET_URL_STYLE` | `virtual` | `virtual` or `path` (older Railway buckets; see the bucket's Credentials tab) |

Copy `.env.example` to `.env` for local development.

## Code Style

- Python 3.11+, line length 100, formatted with Black
- Ruff rules: `E, W, F, I, B, C4, UP, ARG, SIM`; `F401` ignored in `__init__.py`
- mypy with `ignore_missing_imports = true` (ultralytics and cv2 stubs are absent)
- pytest uses `asyncio_mode = "auto"` — no manual `@pytest.mark.asyncio` loop management needed
- All response models are in `app/models.py`; do not scatter Pydantic models elsewhere

## Deployment

Deployed to Railway via `Dockerfile` + `railway.toml`. The Docker image expects model files baked in at `models/crop.pt` and `models/segment.pt`. These `.pt` files are committed to the repo (up to 10 MB allowed by pre-commit hook).
