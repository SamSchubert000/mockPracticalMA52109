"""
Unit tests for cluster_maker/agglomerative.py.

Check that the new module clusters correctly, returns output in the same
format as the k-means functions, rejects invalid input with clear errors,
and works through the package's high-level interface.
"""

import os
import tempfile
import unittest

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cluster_maker import run_clustering
from cluster_maker.agglomerative import agglomerative_clustering, radial_features


class TestAgglomerative(unittest.TestCase):
    """Tests for agglomerative_clustering and radial_features."""

    def setUp(self):
        # Two tight, well-separated groups of 10 points each
        rng = np.random.RandomState(0)
        self.X = np.vstack([
            rng.normal(loc=0.0, scale=0.1, size=(10, 2)),
            rng.normal(loc=10.0, scale=0.1, size=(10, 2)),
        ])

    def test_separates_obvious_groups_and_returns_cluster_means(self):
        labels, centroids = agglomerative_clustering(self.X, k=2)

        self.assertEqual(labels.shape, (20,))
        self.assertEqual(centroids.shape, (2, 2))
        # Each group gets a single label, and the two labels differ
        self.assertEqual(len(set(labels[:10])), 1)
        self.assertEqual(len(set(labels[10:])), 1)
        self.assertNotEqual(labels[0], labels[10])
        # Centroids must be the means of their clusters, as for k-means
        for cluster_id in range(2):
            np.testing.assert_allclose(centroids[cluster_id],
                                       self.X[labels == cluster_id].mean(axis=0))

    def test_radial_features_let_rings_be_separated(self):
        # Two concentric rings: impossible to split by position, easy by radius
        angles = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        inner = np.column_stack([np.cos(angles), np.sin(angles)])
        outer = 3 * inner
        X = np.vstack([inner, outer])

        radii = radial_features(X)
        self.assertEqual(radii.shape, (80, 1))
        np.testing.assert_allclose(radii[:40].ravel(), 1.0)
        np.testing.assert_allclose(radii[40:].ravel(), 3.0)

        labels, _ = agglomerative_clustering(radii, k=2)
        self.assertEqual(len(set(labels[:40])), 1)
        self.assertEqual(len(set(labels[40:])), 1)
        self.assertNotEqual(labels[0], labels[40])

    def test_invalid_input_raises_clear_errors(self):
        with self.assertRaises(ValueError):
            agglomerative_clustering(self.X, k=0)
        with self.assertRaises(ValueError):
            agglomerative_clustering(self.X, k=21)
        with self.assertRaises(ValueError):
            agglomerative_clustering(self.X, k=2, linkage="unknown")
        with self.assertRaises(TypeError):
            agglomerative_clustering(self.X.tolist(), k=2)
        X_nan = self.X.copy()
        X_nan[0, 0] = np.nan
        with self.assertRaises(ValueError):
            agglomerative_clustering(X_nan, k=2)

    def test_available_through_run_clustering(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.csv")
            pd.DataFrame(self.X, columns=["a", "b"]).to_csv(path, index=False)
            result = run_clustering(path, ["a", "b"], algorithm="agglomerative", k=2)

        self.assertEqual(sorted(np.bincount(result["labels"])), [10, 10])
        self.assertGreater(result["metrics"]["silhouette"], 0.9)
        plt.close(result["fig_cluster"])


if __name__ == "__main__":
    unittest.main()
