"""
Step 5: Read and Post-process Output.

Reads raw float data from output ncnn.Mat tensors and applies
task-specific postprocessing. This module provides utilities for
common tasks: classification score parsing, softmax, and top-K sorting.

For detection or segmentation outputs, implement custom postprocessing
by reading Mat data via numpy conversion.
"""

import logging
from typing import List, Tuple

import ncnn
import numpy as np

logger = logging.getLogger(__name__)


def mat_to_numpy(mat: ncnn.Mat) -> np.ndarray:
    """Convert an ncnn.Mat to a numpy array.

    Args:
        mat: Output ncnn.Mat from Extractor.extract().

    Returns:
        Numpy array with the Mat's data. Shape depends on Mat dimensions:
        - 1D: (w,)
        - 2D: (h, w)
        - 3D: (c, h, w)
    """
    return np.array(mat)


def parse_classification_scores(mat: ncnn.Mat) -> np.ndarray:
    """Extract flat classification scores from an output Mat.

    Mirrors the pattern from ncnn's squeezenet.cpp example where
    scores are read via mat[i] indexing over mat.w elements.

    Args:
        mat: Output Mat containing classification logits or probabilities.

    Returns:
        1D numpy array of scores with length equal to the number of classes.
    """
    arr = mat_to_numpy(mat)
    scores = arr.flatten()
    logger.debug("Parsed %d classification scores", len(scores))
    return scores


def softmax(scores: np.ndarray) -> np.ndarray:
    """Apply softmax normalization to convert logits to probabilities.

    Uses the numerically stable formulation with max subtraction.

    Args:
        scores: Raw logit scores as a 1D numpy array.

    Returns:
        Probability distribution (sums to 1.0) as a 1D numpy array.
    """
    shifted = scores - np.max(scores)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores)


def top_k(
    scores: np.ndarray,
    k: int = 5,
    labels: List[str] = None,
) -> List[Tuple[int, float, str]]:
    """Return the top-K scoring indices with their scores and optional labels.

    Args:
        scores: 1D array of classification scores (logits or probabilities).
        k: Number of top results to return.
        labels: Optional list mapping class indices to human-readable names.

    Returns:
        List of (index, score, label) tuples sorted by descending score.
        Label is the class name if labels is provided, otherwise "class_{idx}".

    Example:
        >>> results = top_k(probs, k=3, labels=class_names)
        >>> for idx, score, label in results:
        ...     print(f"{label}: {score:.4f}")
    """
    k = min(k, len(scores))
    # Use argpartition for efficient partial sort
    top_indices = np.argpartition(scores, -k)[-k:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

    results = []
    for idx in top_indices:
        label = labels[idx] if labels and idx < len(labels) else f"class_{idx}"
        results.append((int(idx), float(scores[idx]), label))
        logger.debug("  #%d: %s = %.6f", idx, label, scores[idx])

    return results
