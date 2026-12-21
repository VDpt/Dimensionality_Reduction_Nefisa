# Dimensionality Reduction

**Student Name:** Nefisa Hussen  
**Student ID:** 4232/16

This project demonstrates dimensionality reduction on the built-in scikit-learn
Wine dataset. The dataset contains 178 samples, 13 original features, and 3
wine classes. Each method reduces the data to 2 dimensions.

## Purpose

Dimensionality reduction reduces the number of features while retaining the
most useful information. It can improve visualization, reduce redundancy,
speed up training, and reduce the effects of noise and high-dimensional data.

## Algorithms

### PCA

PCA is an unsupervised, linear method. It finds orthogonal directions with
maximum variance and does not use class labels.

- Folder: `PCA/`
- Script: `PCA/pca_wine.py`
- Output data: `PCA/pca_wine_output.csv`
- Plot: `PCA/pca_result.png`

### LDA

LDA is a supervised, linear method. It uses class labels to maximize separation
between classes. For a dataset with 3 classes, LDA produces at most 2
components.

- Folder: `LDA/`
- Script: `LDA/lda_wine.py`
- Output data: `LDA/lda_wine_output.csv`
- Plot: `LDA/lda_result.png`

## Folder Structure

```text
nef/
|-- README.md
|-- requirements.txt
|-- ml_assignment (1).ipynb
|-- PCA/
|   |-- pca_wine.py
|   |-- pca_wine_output.csv
|   `-- pca_result.png
`-- LDA/
    |-- lda_wine.py
    |-- lda_wine_output.csv
    `-- lda_result.png
```

## Setup and Run

```bash
python -m pip install -r requirements.txt
python PCA/pca_wine.py
python LDA/lda_wine.py
```

For the notebook version, open `ml_assignment (1).ipynb` in Jupyter or Google
Colab and run all cells.

## Interpretation

- **PCA** preserves global variance. A class can overlap in the PCA plot even
  when the original features separate it.
- **LDA** uses class labels to preserve between-class separation. It is therefore
  often more suitable for visualizing labeled classification data.
