"""FastAPI application for salamander detection and cropping."""

import io
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from enum import StrEnum

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pythonjsonlogger import jsonlogger

from app import __version__
from app.detection import SalamanderDetector, SalamanderSegmenter
from app.identification import FeatureStore, SalamanderEmbedder, SalamanderVerifier
from app.identification.feature_store import EMPTY_PHOTO, BucketPersistence
from app.identification.spots import spot_scores
from app.models import (
    BoundingBox,
    CompareEmbeddingsRequest,
    CompareEmbeddingsResponse,
    DetectionResponse,
    EmbeddingResponse,
    HealthResponse,
    SegmentationResponse,
    VerificationResponse,
    VerificationResult,
    VerifyUrlsRequest,
)
from app.utils import pil_to_base64

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


class ImageFormat(StrEnum):
    JPEG = "JPEG"
    PNG = "PNG"


# Configure JSON logging for Railway
log_handler = logging.StreamHandler(sys.stdout)
formatter = jsonlogger.JsonFormatter(
    "%(asctime)s %(name)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log_handler.setFormatter(formatter)

root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)
root_logger.addHandler(log_handler)

logger = logging.getLogger(__name__)

# Global instances
detector: SalamanderDetector | None = None
segmenter: SalamanderSegmenter | None = None
embedder: SalamanderEmbedder | None = None
verifier: SalamanderVerifier | None = None
feature_store: FeatureStore | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize and cleanup resources."""
    global detector, segmenter, embedder, verifier, feature_store
    # Start first: the SIFT feature cache reloads from the bucket in a background
    # thread while the models below load.
    try:
        persistence = BucketPersistence.from_env()
    except Exception as e:  # misconfigured bucket must not keep the API down
        logger.warning(f"Feature bucket disabled: {e}")
        persistence = None
    logger.info(f"Feature cache persistence: {'bucket' if persistence else 'memory only'}")
    feature_store = FeatureStore(persistence=persistence)
    # Startup: Load the YOLO models
    logger.info("Loading YOLO detection model...")
    detector = SalamanderDetector()
    logger.info("Loading YOLO segmentation model...")
    segmenter = SalamanderSegmenter()
    # Load identification models
    logger.info("Loading DINOv2 embedder...")
    embedder = SalamanderEmbedder()
    embedder.load_model()
    # Prime CPU inference so the first real request isn't 10-60s slow (and thus
    # timed out by the caller). See SalamanderEmbedder.warmup.
    logger.info("Warming up DINOv2 inference...")
    _warmup_start = time.time()
    embedder.warmup()
    logger.info(f"DINOv2 warmup complete in {time.time() - _warmup_start:.1f}s")
    logger.info("Initializing SIFT verifier...")
    verifier = SalamanderVerifier()
    yield
    # Shutdown: let pending feature-shard writes reach the bucket.
    logger.info("Shutting down...")
    feature_store.flush()


# Initialize FastAPI app
app = FastAPI(
    title="Salamander Detection API",
    description="API for detecting and cropping salamanders in images using YOLO",
    version=__version__,
    lifespan=lifespan,
)

# Configure CORS for Next.js integration
_origins = os.getenv("ALLOWED_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    # Credentials require explicit origins — wildcard + credentials is invalid per CORS spec
    allow_credentials="*" not in _origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint with API information."""
    return HealthResponse(
        status="healthy",
        yolo_loaded=detector is not None and detector.is_model_loaded(),
        segment_loaded=segmenter is not None and segmenter.is_model_loaded(),
        embedder_loaded=embedder is not None and embedder.is_model_loaded(),
        version=__version__,
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        yolo_loaded=detector is not None and detector.is_model_loaded(),
        segment_loaded=segmenter is not None and segmenter.is_model_loaded(),
        embedder_loaded=embedder is not None and embedder.is_model_loaded(),
        version=__version__,
    )


@app.post("/crop-salamander", response_model=DetectionResponse)
async def crop_salamander(
    file: UploadFile = File(..., description="Image file containing a salamander"),
    confidence: float = Query(
        0.25, ge=0.0, le=1.0, description="Confidence threshold for detection"
    ),
    return_base64: bool = Query(True, description="Whether to return the cropped image as base64"),
    image_format: ImageFormat = Query(
        ImageFormat.JPEG, description="Output image format (JPEG or PNG). JPEG is much faster."
    ),
    image_quality: int = Query(
        85, ge=1, le=95, description="JPEG quality (1-95, only used for JPEG format)"
    ),
    max_size: int = Query(
        1280,
        ge=320,
        le=4096,
        description="Max dimension for detection (image resized if larger). Smaller = faster.",
    ),
):
    """
    Detect and crop a salamander from an uploaded image.

    Args:
        file: Image file (JPEG, PNG, etc.)
        confidence: Confidence threshold for detection (0.0 to 1.0)
        return_base64: Whether to return the cropped image as base64 encoded string
        image_format: Output format (JPEG or PNG). JPEG is 10-20x faster than PNG.
        image_quality: JPEG quality (1-95). Lower = faster but lower quality.
        max_size: Max dimension for detection. Images larger than this will be resized
                  for faster detection. The crop is done on the original full-size image.

    Returns:
        DetectionResponse with detection results and optionally the cropped image
    """
    # Validate detector is loaded
    if detector is None or not detector.is_model_loaded():
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please ensure the YOLO model file is available.",
        )

    # Validate file type
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Please upload an image file.",
        )

    try:
        start_time = time.time()

        # Read and open image
        contents = await file.read()
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Maximum size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            )
        read_time = time.time() - start_time
        logger.info(
            f"Processing image: {file.filename} ({len(contents)} bytes) - read: {read_time:.3f}s"
        )

        decode_start = time.time()
        image = Image.open(io.BytesIO(contents))

        # Convert to RGB if necessary (handles RGBA, grayscale, etc.)
        if image.mode != "RGB":
            image = image.convert("RGB")
        decode_time = time.time() - decode_start
        logger.info(f"Image decode and convert: {decode_time:.3f}s")

        original_width, original_height = image.size
        original_image = image

        # Resize image for faster detection if needed
        scale_factor = 1.0
        if max(original_width, original_height) > max_size:
            resize_start = time.time()
            scale_factor = max_size / max(original_width, original_height)
            new_width = int(original_width * scale_factor)
            new_height = int(original_height * scale_factor)
            image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            resize_time = time.time() - resize_start
            logger.info(
                f"Resized image from {original_width}x{original_height} to {new_width}x{new_height} "
                f"(scale={scale_factor:.3f}) in {resize_time:.3f}s"
            )

        # Run detection
        detect_start = time.time()
        detected, detection_data = detector.detect(image, conf_threshold=confidence)
        detect_time = time.time() - detect_start
        logger.info(f"YOLO detection: {detect_time:.3f}s")

        if not detected or detection_data is None:
            total_time = time.time() - start_time
            logger.info(f"Total time (no detection): {total_time:.3f}s")
            return DetectionResponse(
                success=True,
                message="No salamander detected in the image",
                detected=False,
                bounding_box=None,
                cropped_image=None,
                original_width=original_width,
                original_height=original_height,
            )

        # Rescale bbox coordinates to original image size
        bbox = detection_data["bbox"]
        if scale_factor != 1.0:
            x1_orig = bbox["x1"] / scale_factor
            y1_orig = bbox["y1"] / scale_factor
            x2_orig = bbox["x2"] / scale_factor
            y2_orig = bbox["y2"] / scale_factor
            logger.info(
                f"Rescaling bbox from ({bbox['x1']:.1f},{bbox['y1']:.1f},{bbox['x2']:.1f},{bbox['y2']:.1f}) "
                f"to ({x1_orig:.1f},{y1_orig:.1f},{x2_orig:.1f},{y2_orig:.1f})"
            )
        else:
            x1_orig = bbox["x1"]
            y1_orig = bbox["y1"]
            x2_orig = bbox["x2"]
            y2_orig = bbox["y2"]

        # Crop from original full-size image
        crop_start = time.time()
        cropped_image = original_image.crop((x1_orig, y1_orig, x2_orig, y2_orig))
        crop_time = time.time() - crop_start
        logger.info(f"Image crop: {crop_time:.3f}s")

        # Prepare response
        bbox_data = BoundingBox(
            x1=x1_orig,
            y1=y1_orig,
            x2=x2_orig,
            y2=y2_orig,
            confidence=detection_data["confidence"],
        )

        cropped_base64 = None
        if return_base64:
            encode_start = time.time()
            cropped_base64 = pil_to_base64(
                cropped_image, format=image_format, quality=image_quality
            )
            encode_time = time.time() - encode_start
            logger.info(
                f"Image encoding ({image_format}, quality={image_quality}): {encode_time:.3f}s"
            )

        total_time = time.time() - start_time
        logger.info(f"Total processing time: {total_time:.3f}s")

        return DetectionResponse(
            success=True,
            message="Salamander detected and cropped successfully",
            detected=True,
            bounding_box=bbox_data,
            cropped_image=cropped_base64,
            original_width=original_width,
            original_height=original_height,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing image: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500, detail="Internal server error processing image."
        ) from e


# Background color mapping
BACKGROUND_COLORS = {
    "gray": (150, 150, 150),
    "white": (255, 255, 255),
    "black": (0, 0, 0),
}


@app.post("/segment-salamander", response_model=SegmentationResponse)
async def segment_salamander(
    file: UploadFile = File(..., description="Image file containing a salamander"),
    confidence: float = Query(
        0.25, ge=0.0, le=1.0, description="Confidence threshold for detection"
    ),
    background: str = Query("gray", description="Background color: gray, white, or black"),
    image_format: ImageFormat = Query(
        ImageFormat.JPEG, description="Output image format (JPEG or PNG). JPEG is much faster."
    ),
    image_quality: int = Query(
        85, ge=1, le=95, description="JPEG quality (1-95, only used for JPEG format)"
    ),
):
    """
    Segment a salamander from an uploaded image using YOLO instance segmentation.

    This endpoint provides precise mask-based cropping that removes the background,
    unlike /crop-salamander which returns a rectangular crop with background included.

    Args:
        file: Image file (JPEG, PNG, etc.)
        confidence: Confidence threshold for detection (0.0 to 1.0)
        background: Background color for the segmented image (gray, white, black)
        image_format: Output format (JPEG or PNG). JPEG is faster.
        image_quality: JPEG quality (1-95). Lower = faster but lower quality.

    Returns:
        SegmentationResponse with segmentation results and the masked image
    """
    # Validate segmenter is loaded
    if segmenter is None or not segmenter.is_model_loaded():
        raise HTTPException(
            status_code=503,
            detail="Segmentation model not loaded. Please ensure segment.pt is available.",
        )

    # Validate background color
    if background not in BACKGROUND_COLORS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid background color: {background}. Use: gray, white, or black.",
        )

    # Validate file type
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Please upload an image file.",
        )

    try:
        start_time = time.time()

        # Read and open image
        contents = await file.read()
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Maximum size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            )
        read_time = time.time() - start_time
        logger.info(
            f"Processing image for segmentation: {file.filename} ({len(contents)} bytes) - read: {read_time:.3f}s"
        )

        decode_start = time.time()
        image = Image.open(io.BytesIO(contents))

        # Convert to RGB if necessary
        if image.mode != "RGB":
            image = image.convert("RGB")
        decode_time = time.time() - decode_start
        logger.info(f"Image decode and convert: {decode_time:.3f}s")

        original_width, original_height = image.size

        # Run segmentation
        segment_start = time.time()
        bg_color = BACKGROUND_COLORS[background]
        detected, segmentation_data = segmenter.segment(
            image, conf_threshold=confidence, bg_color=bg_color
        )
        segment_time = time.time() - segment_start
        logger.info(f"YOLO segmentation: {segment_time:.3f}s")

        if not detected or segmentation_data is None:
            total_time = time.time() - start_time
            logger.info(f"Total time (no detection): {total_time:.3f}s")
            return SegmentationResponse(
                success=True,
                message="No salamander detected in the image",
                detected=False,
                bounding_box=None,
                segmented_image=None,
                original_width=original_width,
                original_height=original_height,
                background_color=background,
            )

        # Prepare bbox response
        bbox = segmentation_data["bbox"]
        bbox_data = BoundingBox(
            x1=bbox["x1"],
            y1=bbox["y1"],
            x2=bbox["x2"],
            y2=bbox["y2"],
            confidence=segmentation_data["confidence"],
        )

        # Encode segmented image to base64
        encode_start = time.time()
        segmented_base64 = pil_to_base64(
            segmentation_data["segmented_image"], format=image_format, quality=image_quality
        )
        encode_time = time.time() - encode_start
        logger.info(f"Image encoding ({image_format}, quality={image_quality}): {encode_time:.3f}s")

        total_time = time.time() - start_time
        logger.info(f"Total segmentation time: {total_time:.3f}s")

        return SegmentationResponse(
            success=True,
            message="Salamander segmented successfully",
            detected=True,
            bounding_box=bbox_data,
            segmented_image=segmented_base64,
            original_width=original_width,
            original_height=original_height,
            background_color=background,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing image for segmentation: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500, detail="Internal server error processing image."
        ) from e


@app.get("/model-info")
async def model_info():
    """Get information about the loaded models."""
    return {
        "detection": {
            "loaded": detector is not None and detector.is_model_loaded(),
            "path": str(detector.model_path) if detector else None,
            "exists": detector.model_path.exists() if detector else False,
        },
        "segmentation": {
            "loaded": segmenter is not None and segmenter.is_model_loaded(),
            "path": str(segmenter.model_path) if segmenter else None,
            "exists": segmenter.model_path.exists() if segmenter else False,
        },
        "embedder": {
            "loaded": embedder is not None and embedder.is_model_loaded(),
            "model": embedder.model_name if embedder else None,
            "embedding_dim": embedder.embedding_dim if embedder else None,
        },
    }


@app.post("/embed", response_model=EmbeddingResponse)
async def embed_image(
    file: UploadFile = File(..., description="Segmented salamander image"),
):
    """
    Extract a DINOv2 embedding vector from a salamander image.

    The embedding can be stored in a vector database (e.g., pgvector)
    for similarity search to find candidate matches.

    Args:
        file: Segmented salamander image (PNG with transparency recommended)

    Returns:
        EmbeddingResponse with the normalized embedding vector (384D)
    """
    if embedder is None or not embedder.is_model_loaded():
        raise HTTPException(
            status_code=503,
            detail="Embedder not loaded. DINOv2 model is not available.",
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Please upload an image file.",
        )

    try:
        start_time = time.time()

        # Read and open image
        contents = await file.read()
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Maximum size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            )
        image = Image.open(io.BytesIO(contents))

        # Extract embedding
        embed_start = time.time()
        embedding = embedder.embed(image)
        embed_time = time.time() - embed_start

        total_time = time.time() - start_time
        logger.info(
            f"Embedding extracted: {file.filename} - "
            f"dim={len(embedding)}, embed={embed_time:.3f}s, total={total_time:.3f}s"
        )

        return EmbeddingResponse(
            success=True,
            message="Embedding extracted successfully",
            embedding=embedding.tolist(),
            embedding_dim=len(embedding),
            model=embedder.model_name,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error extracting embedding: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500, detail="Internal server error extracting embedding."
        ) from e


@app.post("/verify", response_model=VerificationResponse)
async def verify_images(
    query: UploadFile = File(..., description="Query image (the new observation)"),
    candidates: list[UploadFile] = File(..., description="Candidate images to compare against"),
    cosine_threshold: float = Query(
        0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Skip patch matching for candidates whose cosine similarity is below this value. "
            "0.0 = disabled. Set to ~0.5 to skip clearly dissimilar candidates."
        ),
    ),
):
    """
    Verify if a query image matches any candidate images using SIFT + RANSAC.

    Detects SIFT keypoints on each spot pattern, matches them with a Lowe ratio
    test, and keeps only geometrically consistent correspondences via RANSAC.
    The score is the inlier ratio. Use this after retrieving candidates from a
    vector database.

    Args:
        query: The query image (new salamander observation)
        candidates: List of candidate images to compare against
        cosine_threshold: Fast-reject threshold on global cosine similarity (optional)

    Returns:
        VerificationResponse with results sorted by similarity score
    """
    if verifier is None:
        raise HTTPException(
            status_code=503,
            detail="Verifier not initialized.",
        )

    if not query.content_type or not query.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid query file type: {query.content_type}",
        )

    if len(candidates) == 0:
        raise HTTPException(
            status_code=400,
            detail="At least one candidate image is required.",
        )

    try:
        start_time = time.time()

        # Load query image
        query_contents = await query.read()
        if len(query_contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Query file too large. Maximum size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            )
        query_image = Image.open(io.BytesIO(query_contents))

        # Load candidate images
        candidate_images = []
        for cand in candidates:
            if not cand.content_type or not cand.content_type.startswith("image/"):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid candidate file type: {cand.content_type}",
                )
            cand_contents = await cand.read()
            if len(cand_contents) > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"Candidate file too large. Maximum size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
                )
            candidate_images.append(Image.open(io.BytesIO(cand_contents)))

        # Run verification
        verify_start = time.time()
        results = verifier.verify_against_many(
            query_image, candidate_images, cosine_threshold=cosine_threshold
        )
        verify_time = time.time() - verify_start

        total_time = time.time() - start_time
        logger.info(
            f"Verification complete: query={query.filename}, "
            f"candidates={len(candidates)}, verify={verify_time:.3f}s, total={total_time:.3f}s"
        )

        # Convert to response model
        result_models = [
            VerificationResult(
                candidate_index=r["candidate_index"],
                is_same=r["is_same"],
                score=r["score"],
                confidence=r["confidence"],
                cosine_similarity=r["cosine_similarity"],
                matches=r["matches"],
                inliers=r["inliers"],
                strip_inliers=r.get("strip_inliers", 0),
                spot_score=0.0,  # only /verify-urls caches spot maps
            )
            for r in results
        ]

        return VerificationResponse(
            success=True,
            message=f"Verified against {len(candidates)} candidates",
            results=result_models,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error during verification: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500, detail="Internal server error during verification."
        ) from e


@app.post("/verify-urls", response_model=VerificationResponse)
def verify_urls(body: VerifyUrlsRequest):
    """
    Verify a query image against many candidates given by URL (SIFT + RANSAC).

    Same scoring as /verify, but images are fetched by URL and their SIFT
    features are cached in memory (see FeatureStore). Each photo is analysed
    once, so a query can be compared against a user's *whole* catalogue instead
    of a short cosine-ranked list — the cosine pre-filter drops true matches.

    Candidates whose image can't be loaded score 0. Defined as a sync endpoint
    so FastAPI runs the CPU/network work on its thread pool.

    Returns:
        VerificationResponse with results sorted by score; candidate_index is the
        position in candidate_urls.
    """
    if verifier is None or feature_store is None:
        raise HTTPException(status_code=503, detail="Verifier not initialized.")

    urls = [body.query_url, *body.candidate_urls]
    disallowed = [u for u in urls if not feature_store.is_allowed(u)]
    if disallowed:
        raise HTTPException(
            status_code=400,
            detail=f"URL host not allowed: {disallowed[0]} (see VERIFY_URL_ALLOWED_HOSTS)",
        )

    try:
        start_time = time.time()
        features = feature_store.get_many(urls)
        fetch_time = time.time() - start_time

        query = features[0]
        if query is None:
            raise HTTPException(status_code=422, detail="Could not load the query image.")
        candidates = [f if f is not None else EMPTY_PHOTO for f in features[1:]]
        candidate_features = [c.base for c in candidates]
        failed = sum(f is None for f in features[1:])

        match_start = time.time()
        results = verifier.verify_features_against_many(
            query.base,
            candidate_features,
            query_strip=query.strip,
            candidate_strips=[c.strip for c in candidates],
        )
        spots = spot_scores(query.spots, [c.spots for c in candidates])
        match_time = time.time() - match_start

        logger.info(
            f"Verify-urls complete: candidates={len(candidate_features)}, failed={failed}, "
            f"fetch={fetch_time:.3f}s, match={match_time:.3f}s"
        )

        return VerificationResponse(
            success=True,
            message=(
                f"Verified against {len(candidate_features)} candidates"
                + (f" ({failed} could not be loaded)" if failed else "")
            ),
            results=[
                VerificationResult(**r, spot_score=spots[r["candidate_index"]]) for r in results
            ],
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error during URL verification: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500, detail="Internal server error during verification."
        ) from e


@app.post("/compare-embeddings", response_model=CompareEmbeddingsResponse)
async def compare_embeddings(body: CompareEmbeddingsRequest):
    """
    Compute cosine similarity between two pre-computed embedding vectors.

    Use this as a fast pre-filter instead of sending raw images to /verify:
    retrieve candidates from the vector DB, compute cosine similarity here,
    then only call /verify for the most promising ones.

    The embeddings must come from /embed and be L2-normalized (they are by default).

    Args:
        body: Two embedding vectors of identical dimension.

    Returns:
        Cosine similarity score between -1 and 1. Higher = more similar.
    """
    if len(body.embedding1) != len(body.embedding2):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Embedding dimensions must match: "
                f"{len(body.embedding1)} vs {len(body.embedding2)}"
            ),
        )

    if len(body.embedding1) == 0:
        raise HTTPException(status_code=400, detail="Embeddings must not be empty.")

    emb1 = np.array(body.embedding1, dtype=np.float32)
    emb2 = np.array(body.embedding2, dtype=np.float32)
    cosine_sim = float(np.dot(emb1, emb2))

    return CompareEmbeddingsResponse(
        cosine_similarity=cosine_sim,
        embedding_dim=len(body.embedding1),
    )
