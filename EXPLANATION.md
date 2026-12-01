# Explanation for Task 2

## What was wrong with the original script and how I fixed it

The script `demo/cluster_plot.py` ran without crashing, but it did not do what it was
designed to do. There were two mistakes.

1. **k was capped at 3.**
   The call to `run_clustering` used `k = min(k, 3)`. `min` returns the smaller of the two
   numbers, so for k = 4 and k = 5 the clustering was actually run with 3 clusters.
   I noticed this because the inertia and silhouette scores for k = 3, 4 and 5 were
   exactly the same, which cannot be right: inertia should go down as k goes up. The
   cluster plots for k = 4 and k = 5 also only showed three colours.
   **Fix:** I commented out the line and replaced it with `k = k`, so each run uses the
   number of clusters it reports.

2. **The silhouette bar chart was never produced.**
   The script only made the chart `if "silhouette_score" in metrics_df.columns`, and then
   plotted `metrics_df["silhouette_score"]`. However, `run_clustering` returns this metric
   under the key `"silhouette"` (as shown in the printed output), so the
   `"silhouette_score"` column never existed. The condition was always false and the
   chart was skipped without any message.
   **Fix:** I changed both the condition and the plotted column to `"silhouette"`. The
   file `demo_data_silhouette.png` is now created.

## What the corrected demo does

Run from the project root with:

```bash
python demo/cluster_plot.py data/demo_data.csv
```

The script:
- checks that an input file was given and exists, and that it has at least two numeric
  columns;
- uses the first two numeric columns as features and standardises them;
- runs the package's own k-means for k = 2, 3, 4 and 5 (with a fixed random seed so the
  results are reproducible) and prints the inertia and silhouette score for each k;
- saves to `demo_output/`, for each k, a plot of the clusters (`demo_data_k<k>.png`) and the
  data with its cluster labels (`demo_data_clustered_k<k>.csv`);
- saves a table of the metrics for all k (`demo_data_metrics.csv`) and a bar chart of the
  silhouette score against k (`demo_data_silhouette.png`).

For `demo_data.csv`, inertia now falls as k increases (185.3, 43.3, 26.1, 21.3) and the
silhouette score is highest at **k = 3** (0.725), which matches the three groups visible in
the plots.

## Overview of the cluster_maker package

`cluster_maker` is a small educational package that covers the whole clustering workflow,
from creating or loading data to evaluating and plotting the results.

- **dataframe_builder**: defines cluster centres and simulates clustered data around them.
- **data_analyser**: calculates descriptive statistics and correlations of a DataFrame.
- **data_exporter**: saves DataFrames to CSV or as a formatted text table.
- **preprocessing**: selects the feature columns (checking they exist and are numeric) and
  standardises them to mean 0 and standard deviation 1.
- **algorithms**: a k-means algorithm written from scratch (choose starting centroids,
  assign each point to its nearest centroid, move each centroid to the mean of its points,
  repeat), and a wrapper around scikit-learn's `KMeans`.
- **evaluation**: measures how good a clustering is, using inertia, the silhouette score
  and the elbow curve.
- **plotting_clustered**: plots 2D clusters with their centroids, and elbow curves.
- **interface**: `run_clustering`, which runs the whole process (load, select features,
  standardise, cluster, evaluate, plot and save) in one call.

`__init__.py` makes the main functions available directly, for example
`from cluster_maker import run_clustering`.
