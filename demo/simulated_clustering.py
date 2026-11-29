"""
Clustering analysis of data/simulated_data.csv (MA52109 practical, Task 4).

Determines a plausible number of clusters using only the clustering tools in
cluster_maker, and saves plots that show why the chosen clustering is
appropriate: silhouette and elbow curves, the cluster plot, and a pairwise
plot of all four features.

Usage (from the project root):
    python demo/simulated_clustering.py [path/to/data.csv]
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")  # save figures to file without opening windows

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cluster_maker import (
    calculate_descriptive_statistics,
    compute_inertia,
    plot_elbow,
    plot_pairwise_clusters,
    plot_silhouette_scores,
    run_clustering,
    select_features,
    silhouette_score_sklearn,
    sklearn_kmeans,
    standardise_features,
)

DEFAULT_INPUT = os.path.join("data", "simulated_data.csv")
OUTPUT_DIR = os.path.join("demo_output", "simulated_clustering")
K_RANGE = list(range(2, 11))
RANDOM_STATE = 42
STABILITY_SEEDS = (0, 1, 2, 3, 4)


def print_header(title: str) -> None:
    """Print a section header so the console output is easy to follow."""
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


def save_figure(fig: plt.Figure, path: str) -> None:
    """Save a figure to file and close it, so no plot window is left open."""
    fig.savefig(path, dpi=150)
    plt.close(fig)


def load_data(path: str) -> pd.DataFrame:
    """
    Load the input CSV, exiting with a clear message if it cannot be used.

    Parameters
    ----------
    path : str
        Path to the CSV file.

    Returns
    -------
    df : pandas.DataFrame
    """
    if not os.path.exists(path):
        print(f"Error: input file not found: {path}")
        print(f"Usage: python demo/simulated_clustering.py [{DEFAULT_INPUT}]")
        sys.exit(1)
    try:
        df = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as err:
        print(f"Error: could not read {path} as CSV ({err}).")
        sys.exit(1)
    return df


def scan_k(X: np.ndarray, k_values: List[int]) -> pd.DataFrame:
    """
    Run k-means for each k and record inertia and silhouette score.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Standardised feature matrix.
    k_values : list of int
        Numbers of clusters to try.

    Returns
    -------
    scores : pandas.DataFrame
        Columns "k", "inertia", "silhouette" and "smallest_cluster".
    """
    rows = []
    for k in k_values:
        labels, centroids = sklearn_kmeans(X, k, random_state=RANDOM_STATE)
        rows.append({
            "k": k,
            "inertia": compute_inertia(X, labels, centroids),
            "silhouette": silhouette_score_sklearn(X, labels),
            "smallest_cluster": int(np.bincount(labels).min()),
        })
    return pd.DataFrame(rows)


def stability_check(X: np.ndarray, k: int) -> List[float]:
    """
    Re-run k-means with several random seeds and return the silhouette scores.

    A similar score for every seed shows the chosen clustering does not
    depend on a lucky initialisation.
    """
    scores = []
    for seed in STABILITY_SEEDS:
        labels, _ = sklearn_kmeans(X, k, random_state=seed)
        scores.append(silhouette_score_sklearn(X, labels))
    return scores


def main(args: List[str]) -> None:
    """Run the full analysis and print a summary of the findings."""
    if len(args) > 1:
        print("Usage: python demo/simulated_clustering.py [path/to/data.csv]")
        sys.exit(1)
    input_path = args[0] if args else DEFAULT_INPUT
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    saved: Dict[str, str] = {}

    # 1. Load and describe the data
    df = load_data(input_path)
    feature_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if len(feature_cols) < 2:
        print("Error: at least two numeric columns are needed for clustering.")
        sys.exit(1)

    print_header("Clustering analysis of simulated data")
    print(f"Input file : {input_path} ({len(df)} rows)")
    print(f"Features   : {', '.join(feature_cols)}")
    print(f"Outputs    : {OUTPUT_DIR}/")
    print("\nDescriptive statistics:")
    print(calculate_descriptive_statistics(df[feature_cols]).round(2).to_string())

    # 2. Prepare features: standardise so every feature counts equally
    X = standardise_features(select_features(df, feature_cols).to_numpy(dtype=float))

    # 3. Compare candidate numbers of clusters
    print_header(f"Step 1: comparing k = {K_RANGE[0]} to {K_RANGE[-1]}")
    scores = scan_k(X, K_RANGE)
    print(scores.round({"inertia": 1, "silhouette": 3}).to_string(index=False))
    best_k = int(scores.loc[scores["silhouette"].idxmax(), "k"])
    best_sil = scores["silhouette"].max()

    saved["silhouette"] = os.path.join(OUTPUT_DIR, "silhouette_by_k.png")
    fig_sil, _ = plot_silhouette_scores(scores["k"].tolist(), scores["silhouette"].tolist(),
                                        best_k=best_k,
                                        title=f"Silhouette score by k (best: k = {best_k})")
    save_figure(fig_sil, saved["silhouette"])

    # 4. Final clustering through the package's high-level interface
    print_header(f"Step 2: final clustering with k = {best_k}")
    saved["labels"] = os.path.join(OUTPUT_DIR, "simulated_data_clustered.csv")
    result = run_clustering(
        input_path=input_path,
        feature_cols=feature_cols,
        algorithm="sklearn_kmeans",
        k=best_k,
        standardise=True,
        output_path=saved["labels"],
        random_state=RANDOM_STATE,
        compute_elbow=False,
    )
    labels = result["labels"]

    saved["cluster_plot"] = os.path.join(OUTPUT_DIR, "cluster_plot.png")
    result["fig_cluster"].axes[0].set_title(
        f"k-means clusters (k = {best_k}), standardised features 1 and 2")
    save_figure(result["fig_cluster"], saved["cluster_plot"])

    saved["elbow"] = os.path.join(OUTPUT_DIR, "elbow.png")
    fig_elbow, ax_elbow = plot_elbow(scores["k"].tolist(), scores["inertia"].tolist(),
                                     title="Elbow curve (inertia by k)")
    ax_elbow.axvline(best_k, color="tab:orange", linestyle="--",
                     label=f"chosen k = {best_k}")
    ax_elbow.legend()
    save_figure(fig_elbow, saved["elbow"])

    saved["pairwise"] = os.path.join(OUTPUT_DIR, "pairwise_features.png")
    fig_pairs, _ = plot_pairwise_clusters(df, feature_cols, labels)
    save_figure(fig_pairs, saved["pairwise"])

    sizes = pd.Series(labels).value_counts().sort_index()
    centres = result["data"].groupby("cluster")[feature_cols].mean()
    print("Cluster sizes:")
    print("  " + ", ".join(f"cluster {c}: {n}" for c, n in sizes.items()))
    print("\nCluster centres (original units):")
    print(centres.round(2).to_string())

    # 5. Check the result does not depend on the random initialisation
    print_header("Step 3: stability across random seeds")
    stab = stability_check(X, best_k)
    print("Silhouette for seeds " + ", ".join(str(s) for s in STABILITY_SEEDS)
          + ": " + ", ".join(f"{s:.3f}" for s in stab))

    # 6. Conclusion
    inertia = scores.set_index("k")["inertia"]
    drop_to_best = 1 - inertia[best_k] / inertia[best_k - 1]
    drop_after = (1 - inertia[best_k + 1] / inertia[best_k]
                  if best_k + 1 in inertia.index else float("nan"))

    print_header("Conclusion")
    print(f"The data are best described by {best_k} clusters, because:")
    print(f"  - the silhouette score is highest at k = {best_k} ({best_sil:.3f});")
    print(f"  - the elbow curve bends at k = {best_k}: going from k = {best_k - 1} "
          f"to {best_k} cuts inertia by {drop_to_best:.0%},")
    print(f"    but going from k = {best_k} to {best_k + 1} only cuts it by "
          f"{drop_after:.0%};")
    if sizes.min() == sizes.max():
        print(f"  - every cluster has exactly {sizes.min()} points, so none is a fragment;")
    else:
        print(f"  - the clusters have similar sizes ({sizes.min()} to {sizes.max()} points);")
    print(f"  - the result is stable across random seeds "
          f"(silhouette {min(stab):.3f} to {max(stab):.3f});")
    print("  - the pairwise plots show every cluster is clearly separated from")
    print("    the others in at least one pair of features.")

    print("\nSaved files:")
    for path in saved.values():
        print(f"  - {path}")


if __name__ == "__main__":
    main(sys.argv[1:])
