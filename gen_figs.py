"""Generate the Iris figures used in the classification-algorithms survey.

The script reads the archived ``iris.csv`` snapshot directly, so the figures do
not depend on scikit-learn's bundled copy of the dataset.
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

DATA_PATH = Path(__file__).with_name("iris.csv")
FEATURE_COLUMNS = ("sepal_length", "sepal_width", "petal_length", "petal_width")
species = np.array(["setosa", "versicolor", "virginica"])
species_to_index = {name: index for index, name in enumerate(species)}


def load_iris_snapshot(path=DATA_PATH):
    """Load the archived Iris snapshot without relying on sklearn's data loader."""
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    X = np.column_stack([data[name] for name in FEATURE_COLUMNS]).astype(float)
    y = np.array([species_to_index[name] for name in data["species"]], dtype=int)
    return X, y


X, y = load_iris_snapshot()
print(f"Loaded {len(y)} rows from {DATA_PATH.name}")

COL = ["#d62728", "#2ca02c", "#1f77b4"]

# ----------------------------------------------------------------------------
# FIG 5: real decision boundaries of four classifiers on Iris projected to 2D
# ----------------------------------------------------------------------------
Xs = StandardScaler().fit_transform(X)
Xp = PCA(n_components=2, random_state=0).fit_transform(Xs)

clfs = {
    "Logistic regression": LogisticRegression(max_iter=1000, random_state=0),
    "SVM (RBF kernel)": SVC(kernel="rbf", gamma="scale", random_state=0),
    "k-nearest neighbors": KNeighborsClassifier(n_neighbors=5),
    "Decision tree": DecisionTreeClassifier(max_depth=4, random_state=0),
}
xx, yy = np.meshgrid(np.linspace(Xp[:, 0].min() - 0.6, Xp[:, 0].max() + 0.6, 240),
                     np.linspace(Xp[:, 1].min() - 0.6, Xp[:, 1].max() + 0.6, 240))
grid = np.c_[xx.ravel(), yy.ravel()]

fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.8))
legend_handles = []
for ax, (name, clf) in zip(axes.ravel(), clfs.items()):
    clf.fit(Xp, y)
    Z = clf.predict(grid).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.18, cmap=matplotlib.colors.ListedColormap(COL))
    for c in range(3):
        handle = ax.scatter(Xp[y == c, 0], Xp[y == c, 1], s=14, c=COL[c],
                            edgecolors="k", linewidths=0.3)
        if len(legend_handles) < 3:
            legend_handles.append(handle)
    ax.set_title(name, fontsize=13)
    ax.set_xlabel("PC1", fontsize=12)
    ax.set_ylabel("PC2", fontsize=12)
    ax.tick_params(labelsize=10)
fig.legend(legend_handles, species, loc="upper center", ncol=3,
           fontsize=11, frameon=False)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig("fig_boundaries.png", dpi=300, bbox_inches="tight")
print("Saved fig_boundaries.png")

# Five-fold stratified CV accuracy for the four classifiers above.
# Two protocols: the four standardized features, and the 2-D PCA projection
# displayed in fig_boundaries.png. These are the numbers quoted in the paper.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
print("5-FOLD ACCURACY")
for label, Z in [("4-D standardized", Xs), ("2-D PCA (Fig. 5)", Xp)]:
    print(label)
    for name, clf in clfs.items():
        scores = cross_val_score(clf, Z, y, cv=cv)
        print(f"  {name:22s} {scores.mean():.3f} +/- {scores.std():.3f}")

# ----------------------------------------------------------------------------
# FIG 4: clustering after dimensionality reduction (real Iris, 4 features)
# ----------------------------------------------------------------------------
Xr = StandardScaler().fit_transform(X)
Xp2 = PCA(n_components=2, random_state=0).fit_transform(Xr)
Xt = TSNE(n_components=2, random_state=0, init="pca").fit_transform(Xr)


def align_cluster_labels(labels, truth, n_classes=3):
    """Match arbitrary cluster IDs to class IDs by maximum overlap."""
    contingency = np.zeros((n_classes, n_classes), dtype=int)
    for true_label, cluster_label in zip(truth, labels):
        contingency[true_label, cluster_label] += 1
    true_index, cluster_index = linear_sum_assignment(-contingency)
    mapping = {cluster: true for true, cluster in zip(true_index, cluster_index)}
    return np.array([mapping[label] for label in labels], dtype=int)


def cluster_score(Xin):
    km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(Xin)
    ari = adjusted_rand_score(y, km.labels_)
    nmi = normalized_mutual_info_score(y, km.labels_)
    aligned = align_cluster_labels(km.labels_, y)
    return aligned, ari, nmi

lab_raw, ari_raw, nmi_raw = cluster_score(Xr)
lab_pca, ari_pca, nmi_pca = cluster_score(Xp2)
lab_ts, ari_ts, nmi_ts = cluster_score(Xt)

fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.8))
legend_handles = []

axes[0, 0].set_title("True species (PCA)", fontsize=13)
for c in range(3):
    handle = axes[0, 0].scatter(
        Xp2[y == c, 0], Xp2[y == c, 1], s=14, c=COL[c],
        edgecolors="k", linewidths=0.3
    )
    legend_handles.append(handle)
axes[0, 0].set_xlabel("PC1", fontsize=12)
axes[0, 0].set_ylabel("PC2", fontsize=12)

axes[0, 1].scatter(Xp2[:, 0], Xp2[:, 1], s=14,
                   c=[COL[label] for label in lab_raw],
                   edgecolors="k", linewidths=0.3)
axes[0, 1].set_title("K-means: raw 4-D\n(PCA view)", fontsize=13)
axes[0, 1].set_xlabel("PC1", fontsize=12)
axes[0, 1].set_ylabel("PC2", fontsize=12)

axes[1, 0].scatter(Xp2[:, 0], Xp2[:, 1], s=14,
                   c=[COL[label] for label in lab_pca],
                   edgecolors="k", linewidths=0.3)
axes[1, 0].set_title("K-means: PCA 2-D", fontsize=13)
axes[1, 0].set_xlabel("PC1", fontsize=12)
axes[1, 0].set_ylabel("PC2", fontsize=12)

axes[1, 1].scatter(Xt[:, 0], Xt[:, 1], s=14,
                   c=[COL[label] for label in lab_ts],
                   edgecolors="k", linewidths=0.3)
axes[1, 1].set_title("K-means: t-SNE 2-D", fontsize=13)
axes[1, 1].set_xlabel("t-SNE 1", fontsize=12)
axes[1, 1].set_ylabel("t-SNE 2", fontsize=12)

for ax in axes.ravel():
    ax.tick_params(labelsize=10)
fig.legend(legend_handles, species, loc="upper center", ncol=3,
           fontsize=11, frameon=False)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig("fig_clustdr.png", dpi=300, bbox_inches="tight")
print("Saved fig_clustdr.png")

print("METRICS")
print(f"raw : ARI={ari_raw:.3f}  NMI={nmi_raw:.3f}")
print(f"pca : ARI={ari_pca:.3f}  NMI={nmi_pca:.3f}")
print(f"tsne: ARI={ari_ts:.3f}  NMI={nmi_ts:.3f}")
