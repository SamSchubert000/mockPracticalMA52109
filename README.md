# cluster_maker
`cluster_maker` is a small, educational Python package for clustering analysis.
It covers the whole workflow: generating or loading data, preparing features,
running clustering algorithms, evaluating the results and plotting them.

## Allowed libraries
The package only uses:

- Python standard library  
- NumPy  
- pandas  
- matplotlib  
- SciPy  
- scikit-learn  

No other third-party libraries are required and/or are permitted.

## Main features
- **Data generation**: define cluster centres and simulate Gaussian clustered data
  (`define_dataframe_structure`, `simulate_data`).
- **Preprocessing**: select numeric feature columns with clear errors for missing
  or non-numeric columns, and standardise features (`select_features`,
  `standardise_features`).
- **Clustering algorithms**:
  - k-means, both a manual implementation (`kmeans`) and a wrapper around
    scikit-learn (`sklearn_kmeans`);
  - agglomerative (hierarchical) clustering (`agglomerative_clustering`), plus
    `radial_features` for ring-shaped data, where clusters depend on the
    distance from a centre.
- **Evaluation**: inertia, silhouette score and elbow curves (`compute_inertia`,
  `silhouette_score_sklearn`, `elbow_curve`).
- **Plotting**: 2D cluster plots with centroids, and elbow plots
  (`plot_clusters_2d`, `plot_elbow`).
- **High-level interface**: `run_clustering` runs load → select → standardise →
  cluster → evaluate → plot → export in one call, with
  `algorithm="kmeans"`, `"sklearn_kmeans"` or `"agglomerative"`.
- **Export and analysis**: descriptive statistics, correlations, and CSV or
  formatted-text export.

## Quick example
```python
from cluster_maker import run_clustering

result = run_clustering(
    input_path="data/demo_data.csv",
    feature_cols=["x1", "x2"],
    algorithm="sklearn_kmeans",
    k=3,
    random_state=42,
)
print(result["metrics"])                       # inertia and silhouette score
result["fig_cluster"].savefig("clusters.png")  # 2D cluster plot
```

## Package root directory structure
- `cluster_maker/` - Package directory  
- `demo/` – example scripts  
- `data/` - csv data file used by the example scripts
- `tests/` – basic unit tests using the standard library `unittest`
- `demo_output/` – plots and CSV files written by the demo scripts (created
  automatically, not tracked by git)

## Installation (local use)
From the root directory of the project (the directory containing `pyproject.toml`), run:

```bash
python -m pip install -e .
```

This installs the package in editable mode, making `cluster_maker` available for import. Changes to the Python source files take effect without reinstalling the package, so you can modify the code and re-run tests or demos directly.

Make sure you have activated the intended Python environment before installing the package.

## Notes on pyproject.toml and the *.egg-info directory
This project includes a small file named pyproject.toml.
You do not need to open or edit it. Its only purpose is to tell Python/pip
that this folder is a valid installable package. Without it, the command
`python -m pip install -e .` would fail.

When you run the installation command, pip automatically creates a directory
called something like:

`cluster_maker.egg-info/`

This folder contains package metadata used internally by Python (file lists,
version information, etc.). It is generated automatically and should not be
edited.

## Running the tests
From the project root:

```bash
python -m unittest discover -s tests -v
```

## Demo scripts
Run from the project root. Each script prints its results and saves its plots
under `demo_output/`; no plot windows are opened.

| Command | What it does |
|---------|--------------|
| `python demo/cluster_plot.py data/demo_data.csv` | k-means for k = 2–5 on a 2D dataset, with cluster plots and a silhouette comparison |
| `python demo/simulated_clustering.py` | Finds the number of clusters in `simulated_data.csv` (k = 6), using silhouette, elbow, stability and pairwise plots |
| `python demo/demo_agglomerative.py` | Separates four concentric rings in `difficult_dataset.csv` with agglomerative clustering on distance from the centre, and shows why k-means fails |
