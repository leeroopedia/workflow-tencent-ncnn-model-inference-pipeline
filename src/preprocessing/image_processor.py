"""
Step 3: Prepare Input Data.

Converts raw image data into an ncnn.Mat tensor with appropriate resizing,
pixel format conversion, mean subtraction, and normalization. These
operations mirror Mat::from_pixels_resize and Mat::substract_mean_normalize
from the C++ API.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import ncnn
import numpy as np

logger = logging.getLogger(__name__)

# ncnn pixel format constants (mirrors ncnn::Mat::PIXEL_* enum)
PIXEL_RGB = ncnn.Mat.PixelType.PIXEL_RGB
PIXEL_BGR = ncnn.Mat.PixelType.PIXEL_BGR
PIXEL_GRAY = ncnn.Mat.PixelType.PIXEL_GRAY
PIXEL_BGR2RGB = ncnn.Mat.PixelType.PIXEL_BGR2RGB
PIXEL_RGB2BGR = ncnn.Mat.PixelType.PIXEL_RGB2BGR


@dataclass
class ImageProcessor:
    """Preprocesses images into ncnn.Mat tensors for inference.

    Handles the complete preprocessing pipeline: pixel format conversion,
    resizing, mean subtraction, and normalization in the order expected
    by ncnn models.

    Args:
        target_width: Width to resize images to (model input width).
        target_height: Height to resize images to (model input height).
        mean_vals: Per-channel mean values to subtract. None to skip.
        norm_vals: Per-channel normalization (scale) values. None to skip.
        pixel_type: Pixel format conversion enum (e.g., PIXEL_BGR, PIXEL_BGR2RGB).

    Example:
        >>> processor = ImageProcessor(
        ...     target_width=227, target_height=227,
        ...     mean_vals=[104.0, 117.0, 123.0],
        ...     pixel_type=ncnn.Mat.PixelType.PIXEL_BGR,
        ... )
        >>> mat = processor.process(image_bgr)
    """

    target_width: int = 224
    target_height: int = 224
    mean_vals: Optional[List[float]] = None
    norm_vals: Optional[List[float]] = None
    pixel_type: int = 2  # PIXEL_BGR

    def process(self, image: np.ndarray) -> ncnn.Mat:
        """Convert a numpy image array to a preprocessed ncnn.Mat.

        Args:
            image: Input image as a numpy array with shape (H, W, C) and
                dtype uint8. Channel order must match pixel_type.

        Returns:
            Preprocessed ncnn.Mat ready for Extractor.input().
        """
        h, w = image.shape[:2]

        logger.debug(
            "Processing image: %dx%d -> %dx%d",
            w, h, self.target_width, self.target_height,
        )

        # from_pixels_resize performs color conversion and bilinear resize
        # in a single optimized pass
        mat = ncnn.Mat.from_pixels_resize(
            image,
            self.pixel_type,
            w,
            h,
            self.target_width,
            self.target_height,
        )

        # Apply mean subtraction and normalization in-place
        mean = self.mean_vals if self.mean_vals else None
        norm = self.norm_vals if self.norm_vals else None
        mat.substract_mean_normalize(mean, norm)

        logger.debug(
            "Preprocessed Mat: w=%d, h=%d, c=%d",
            mat.w, mat.h, mat.c,
        )

        return mat
