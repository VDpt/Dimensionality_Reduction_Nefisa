from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


OUTPUT_DIR = Path(__file__).resolve().parent

wine = load_wine()
X = pd.DataFrame(wine.data, columns=wine.feature_names)
y = wine.target

print("PCA - PRINCIPAL COMPONENT ANALYSIS")
print("-" * 40)
print("Original shape:", X.shape)
print("Samples:", X.shape[0])
print("Features:", X.shape[1])
print("Classes:", len(wine.target_names))

X_scaled = StandardScaler().fit_transform(X)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
pca_df["wine_class"] = [
    wine.target_names[class_id] for class_id in y
]

print("\nReduced shape:", pca_df[["PC1", "PC2"]].shape)
print(
    "PC1 explained variance:",
    f"{pca.explained_variance_ratio_[0]:.4f}",
)
print(
    "PC2 explained variance:",
    f"{pca.explained_variance_ratio_[1]:.4f}",
)
print(
    "Total explained variance:",
    f"{pca.explained_variance_ratio_.sum():.4f}",
)
print("\nFirst five reduced rows:")
print(pca_df.head().round(3).to_string(index=False))

pca_df.to_csv(OUTPUT_DIR / "pca_wine_output.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 6))
for class_id, class_name in enumerate(wine.target_names):
    mask = y == class_id
    ax.scatter(
        X_pca[mask, 0],
        X_pca[mask, 1],
        label=class_name,
    )

ax.set_xlabel("Principal Component 1")
ax.set_ylabel("Principal Component 2")
ax.set_title("PCA on the Wine Dataset")
ax.legend(title="Wine class")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "pca_result.png", dpi=150)

print("\nPCA outputs saved in:", OUTPUT_DIR)
