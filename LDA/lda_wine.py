from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler


OUTPUT_DIR = Path(__file__).resolve().parent

wine = load_wine()
X = pd.DataFrame(wine.data, columns=wine.feature_names)
y = wine.target

print("LDA - LINEAR DISCRIMINANT ANALYSIS")
print("-" * 40)
print("Original shape:", X.shape)
print("Samples:", X.shape[0])
print("Features:", X.shape[1])
print("Classes:", len(wine.target_names))

X_scaled = StandardScaler().fit_transform(X)

# A 3-class LDA problem can have at most 3 - 1 = 2 components.
lda = LinearDiscriminantAnalysis(n_components=2)
X_lda = lda.fit_transform(X_scaled, y)

lda_df = pd.DataFrame(X_lda, columns=["LD1", "LD2"])
lda_df["wine_class"] = [
    wine.target_names[class_id] for class_id in y
]

print("\nReduced shape:", lda_df[["LD1", "LD2"]].shape)
print("Explained variance ratios:")
for component, ratio in enumerate(
    lda.explained_variance_ratio_,
    start=1,
):
    print(f"LD{component}: {ratio:.4f} ({ratio * 100:.2f}%)")

print("\nFirst five reduced rows:")
print(lda_df.head().round(3).to_string(index=False))

lda_df.to_csv(OUTPUT_DIR / "lda_wine_output.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 6))
for class_id, class_name in enumerate(wine.target_names):
    mask = y == class_id
    ax.scatter(
        X_lda[mask, 0],
        X_lda[mask, 1],
        label=class_name,
    )

ax.set_xlabel("Linear Discriminant 1")
ax.set_ylabel("Linear Discriminant 2")
ax.set_title("LDA on the Wine Dataset")
ax.legend(title="Wine class")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "lda_result.png", dpi=150)

print("\nLDA outputs saved in:", OUTPUT_DIR)
