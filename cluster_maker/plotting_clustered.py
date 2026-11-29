###
## cluster_maker
## James Foadi - University of Bath
## November 2025
###

"""
Plotting functions for clustering results.

Every function returns the matplotlib Figure and Axes without showing them,
so the caller decides whether to save, show or close the figure.
"""

from __future__ import annotations

from typing import List, Tuple, Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


def plot_clusters_2d(
    X: np.ndarray,
    labels: np.ndarray,
    centroids: Optional[np.ndarray] = None,
    title: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot clustered data in 2D using the first two features.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (k, n_features) or None
    title : str or None

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    if X.shape[1] < 2:
        raise ValueError("X must have at least 2 features for a 2D plot.")

    fig, ax = plt.subplots()
    scatter = ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", alpha=0.9)

    if centroids is not None:
        # Plot each centroid with the color of its cluster
        for i in range(len(centroids)):
            ax.scatter(
                centroids[i, 0],
                centroids[i, 1],
                marker="h",
                s=200,
                linewidths=2,
                c=[i],                    # <- use same “c” as labels
                cmap=scatter.cmap,        # <- same colormap
                norm=scatter.norm,        # <- same normalisation
                edgecolor="black",
                label="Centroids" if i == 0 else "",
            )
        ax.legend()

    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    if title:
        ax.set_title(title)

    fig.colorbar(scatter, ax=ax, label="Cluster label")
    fig.tight_layout()
    return fig, ax


def plot_elbow(
    k_values: List[int],
    inertias: List[float],
    title: str = "Elbow Curve",
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot inertia vs k (elbow method).

    Parameters
    ----------
    k_values : list of int
    inertias : list of float
    title : str, default "Elbow Curve"

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    if len(k_values) != len(inertias):
        raise ValueError("k_values and inertias must have the same length.")

    fig, ax = plt.subplots()
    ax.plot(k_values, inertias, marker="o")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia")
    ax.set_title(title)
    ax.grid(True)
    fig.tight_layout()
    return fig, ax


def cluster_colour(cluster_id: int, n_clusters: int) -> Tuple[float, float, float, float]:
    """
    Return the colour of a cluster, matching the colours used by plot_clusters_2d.

    plot_clusters_2d scales the "tab10" colormap over the cluster labels, so
    this function applies the same scaling. Using it keeps a cluster the same
    colour in every figure.

    Parameters
    ----------
    cluster_id : int
        Cluster label, from 0 to n_clusters - 1.
    n_clusters : int
        Total number of clusters.

    Returns
    -------
    colour : tuple of 4 floats
        RGBA colour.
    """
    norm = Normalize(vmin=0, vmax=max(n_clusters - 1, 1))
    return plt.get_cmap("tab10")(norm(cluster_id))


def plot_silhouette_scores(
    k_values: Sequence[int],
    scores: Sequence[float],
    best_k: Optional[int] = None,
    title: str = "Silhouette score by number of clusters",
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Bar chart of silhouette score against k, optionally highlighting one k.

    Parameters
    ----------
    k_values : sequence of int
    scores : sequence of float
        Silhouette score for each value in k_values.
    best_k : int or None, default None
        If given, this bar is highlighted in orange.
    title : str

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    if len(k_values) != len(scores):
        raise ValueError("k_values and scores must have the same length.")

    colours = ["tab:orange" if k == best_k else "tab:blue" for k in k_values]
    fig, ax = plt.subplots()
    ax.bar(k_values, scores, color=colours)
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette score")
    ax.set_title(title)
    ax.set_xticks(list(k_values))
    fig.tight_layout()
    return fig, ax


def plot_pairwise_clusters(
    data: pd.DataFrame,
    feature_cols: List[str],
    labels: np.ndarray,
    title: str = "Pairwise feature plots coloured by cluster",
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Scatter matrix of every pair of features, coloured by cluster.

    Off-diagonal panels are scatter plots of one feature against another;
    diagonal panels are histograms of each feature, split by cluster. Unlike
    plot_clusters_2d, this shows all features, not just the first two.

    Parameters
    ----------
    data : pandas.DataFrame
        Data in its original units.
    feature_cols : list of str
        Columns to plot (at least 2).
    labels : ndarray of shape (n_samples,)
    title : str

    Returns
    -------
    fig : matplotlib Figure
    axes : ndarray of matplotlib Axes, shape (n_features, n_features)
    """
    n = len(feature_cols)
    if n < 2:
        raise ValueError("At least two feature columns are needed for a pairwise plot.")
    if len(labels) != len(data):
        raise ValueError("labels must have one entry per row of data.")

    cluster_ids = np.unique(labels)
    fig, axes = plt.subplots(n, n, figsize=(2.6 * n, 2.6 * n))
    for i, row_col in enumerate(feature_cols):
        for j, col_col in enumerate(feature_cols):
            ax = axes[i, j]
            for cluster_id in cluster_ids:
                colour = cluster_colour(cluster_id, len(cluster_ids))
                mask = labels == cluster_id
                if i == j:
                    ax.hist(data.loc[mask, row_col], bins=12, alpha=0.6, color=colour)
                else:
                    ax.scatter(data.loc[mask, col_col], data.loc[mask, row_col],
                               color=colour, s=8, label=f"Cluster {cluster_id}")
            if i == n - 1:
                ax.set_xlabel(col_col)
            if j == 0:
                ax.set_ylabel(row_col)

    handles, names = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=len(cluster_ids),
               bbox_to_anchor=(0.5, 0.965), markerscale=2)
    fig.suptitle(f"{title} (diagonal: histograms)")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig, axes
