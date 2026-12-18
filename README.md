# Wine classification with K-nearest neighbors

[Open the executed notebook](knn-classification.ipynb) · [Dataset reference](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html)

How much does scaling matter for a distance-based classifier? On the same five training folds, standardizing the features raised mean validation accuracy at **k = 3 from 73.23% to 95.02%**.

The notebook uses the 178 wines in scikit-learn’s built-in Wine dataset. It predicts one of three cultivars from 13 chemical measurements. No separate data download is needed.

## Results

| Feature treatment | Neighbors | Mean validation accuracy |
| --- | ---: | ---: |
| Raw measurements | 3 | 73.23% |
| Standardized measurements | 3 | 95.02% |
| Standardized measurements, selected model | 45 | 96.45% |

**Held-out accuracy: 91.67% (33 of 36 wines).** All three errors involved wines from class 1. Two were assigned to class 0 and one to class 2. With only 36 test samples, a single prediction changes accuracy by 2.78 percentage points.

## Why scaling changed the result

Proline ranges from 278 to 1,680 in this dataset, while hue ranges from 0.48 to 1.71. With raw Euclidean distances, a small difference in proline can outweigh the entire range of hue. Standardization changes which samples count as neighbors.

## Evaluation design

1. Reserve 20% of the observations with a stratified split (seed 11).
2. Compare raw and scaled features at every odd k from 3 through 51 using five stratified folds (seed 123) on the 142 training rows.
3. Fit the scaler inside each fold with a scikit-learn pipeline. Choose the highest mean validation accuracy before inspecting the test labels.
4. Refit on the training set and evaluate once on the held-out set. The notebook includes the validation curves, confusion matrix, and per-class precision, recall, and F1 scores.

## Run locally

With Python 3.12 installed, run these commands in the project directory.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS or Linux: source .venv/bin/activate
python -m pip install jupyterlab pandas==2.2.3 scikit-learn==1.8.0 matplotlib==3.10.8
jupyter lab knn-classification.ipynb
```

Choose **Run → Run All Cells**. To reproduce the reported results, keep both random seeds and the package versions above.

## Credits

Adapted from the training notebook *KNN for Classification*. The revised workflow separates model selection from test evaluation. Data comes from the [UCI Wine dataset](https://archive.ics.uci.edu/dataset/109/wine) distributed with scikit-learn.
