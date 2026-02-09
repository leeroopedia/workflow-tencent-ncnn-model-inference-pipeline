"""Tests for postprocessing utilities."""

import numpy as np
import pytest

from src.postprocessing.output_parser import softmax, top_k


class TestSoftmax:
    def test_output_sums_to_one(self):
        logits = np.array([1.0, 2.0, 3.0, 4.0])
        probs = softmax(logits)
        assert abs(probs.sum() - 1.0) < 1e-6

    def test_preserves_ordering(self):
        logits = np.array([1.0, 3.0, 2.0])
        probs = softmax(logits)
        assert probs[1] > probs[2] > probs[0]

    def test_numerically_stable_with_large_values(self):
        logits = np.array([1000.0, 1001.0, 1002.0])
        probs = softmax(logits)
        assert not np.any(np.isnan(probs))
        assert abs(probs.sum() - 1.0) < 1e-6

    def test_uniform_input(self):
        logits = np.array([5.0, 5.0, 5.0, 5.0])
        probs = softmax(logits)
        np.testing.assert_allclose(probs, 0.25, atol=1e-6)


class TestTopK:
    def test_returns_correct_count(self):
        scores = np.array([0.1, 0.5, 0.3, 0.8, 0.2])
        results = top_k(scores, k=3)
        assert len(results) == 3

    def test_sorted_descending(self):
        scores = np.array([0.1, 0.5, 0.3, 0.8, 0.2])
        results = top_k(scores, k=3)
        assert results[0][1] >= results[1][1] >= results[2][1]

    def test_correct_indices(self):
        scores = np.array([0.1, 0.5, 0.3, 0.8, 0.2])
        results = top_k(scores, k=2)
        indices = [r[0] for r in results]
        assert indices == [3, 1]

    def test_with_labels(self):
        scores = np.array([0.1, 0.9, 0.5])
        labels = ["cat", "dog", "bird"]
        results = top_k(scores, k=2, labels=labels)
        assert results[0][2] == "dog"
        assert results[1][2] == "bird"

    def test_k_larger_than_array(self):
        scores = np.array([0.1, 0.5])
        results = top_k(scores, k=10)
        assert len(results) == 2

    def test_without_labels_uses_class_prefix(self):
        scores = np.array([0.9, 0.1])
        results = top_k(scores, k=1)
        assert results[0][2] == "class_0"
