"""Pydantic models for request/response validation."""

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Bounding box coordinates."""

    x1: float = Field(..., description="Top-left x coordinate")
    y1: float = Field(..., description="Top-left y coordinate")
    x2: float = Field(..., description="Bottom-right x coordinate")
    y2: float = Field(..., description="Bottom-right y coordinate")
    confidence: float = Field(..., description="Detection confidence score", ge=0, le=1)


class DetectionResponse(BaseModel):
    """Response model for salamander detection."""

    success: bool = Field(..., description="Whether detection was successful")
    message: str = Field(..., description="Status message")
    detected: bool = Field(..., description="Whether a salamander was detected")
    bounding_box: BoundingBox | None = Field(
        None, description="Bounding box of detected salamander"
    )
    cropped_image: str | None = Field(None, description="Base64 encoded cropped image")
    original_width: int = Field(..., description="Original image width")
    original_height: int = Field(..., description="Original image height")


class SegmentationResponse(BaseModel):
    """Response model for salamander segmentation."""

    success: bool = Field(..., description="Whether segmentation was successful")
    message: str = Field(..., description="Status message")
    detected: bool = Field(..., description="Whether a salamander was detected")
    bounding_box: BoundingBox | None = Field(
        None, description="Bounding box of detected salamander"
    )
    segmented_image: str | None = Field(
        None, description="Base64 encoded segmented image with background removed"
    )
    original_width: int = Field(..., description="Original image width")
    original_height: int = Field(..., description="Original image height")
    background_color: str = Field(..., description="Background color used (gray, white, black)")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(..., description="Service status")
    yolo_loaded: bool = Field(..., description="Whether YOLO model is loaded")
    segment_loaded: bool = Field(False, description="Whether segmentation model is loaded")
    embedder_loaded: bool = Field(False, description="Whether DINOv2 embedder is loaded")
    version: str = Field(..., description="API version")


class EmbeddingResponse(BaseModel):
    """Response model for embedding extraction."""

    success: bool = Field(..., description="Whether extraction was successful")
    message: str = Field(..., description="Status message")
    embedding: list[float] | None = Field(None, description="Normalized embedding vector")
    embedding_dim: int = Field(..., description="Embedding dimension")
    model: str = Field(..., description="Model used for extraction")


class VerificationResult(BaseModel):
    """Result of a single verification."""

    candidate_index: int = Field(..., description="Index of the candidate image")
    is_same: bool = Field(..., description="Whether likely the same individual")
    score: float = Field(..., description="Similarity score (0-1)")
    confidence: str = Field(..., description="Confidence level: low, medium, high")
    cosine_similarity: float = Field(
        0.0, description="Cosine similarity between DINOv2 embeddings (-1 to 1)"
    )
    matches: int = Field(0, description="Number of raw SIFT matches (deprecated, always 0)")
    inliers: int = Field(0, description="Number of RANSAC inliers (deprecated, always 0)")
    strip_inliers: int = Field(
        0,
        description=(
            "RANSAC inliers between the straightened (unbent) salamanders. Ranking signal "
            "for 'candidates to verify'; does not affect is_same. 0 when not computed."
        ),
    )
    spot_score: float = Field(
        0.0,
        description=(
            "Overlap of the yellow spot patterns of the straightened salamanders (about 0-1). "
            "Best ranking signal for 'candidates to verify'; does not affect is_same. "
            "0 when not computed."
        ),
    )


class VerificationResponse(BaseModel):
    """Response model for SIFT verification."""

    success: bool = Field(..., description="Whether verification was successful")
    message: str = Field(..., description="Status message")
    results: list[VerificationResult] = Field(
        default_factory=list, description="Verification results sorted by score"
    )


MAX_VERIFY_URL_CANDIDATES = 5000


class VerifyUrlsRequest(BaseModel):
    """Request model for URL-based verification against many candidates."""

    query_url: str = Field(..., description="URL of the query (segmented) image")
    candidate_urls: list[str] = Field(
        ...,
        min_length=1,
        max_length=MAX_VERIFY_URL_CANDIDATES,
        description="URLs of the candidate (segmented) images",
    )


class CompareEmbeddingsRequest(BaseModel):
    """Request model for embedding comparison."""

    embedding1: list[float] = Field(..., description="First normalized embedding vector")
    embedding2: list[float] = Field(..., description="Second normalized embedding vector")


class CompareEmbeddingsResponse(BaseModel):
    """Response model for embedding comparison."""

    cosine_similarity: float = Field(
        ..., description="Cosine similarity between the two embeddings (-1 to 1)"
    )
    embedding_dim: int = Field(..., description="Embedding dimension")
