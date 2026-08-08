# Support Vector Machine Classification Projects

A complete, reproducible SVM portfolio created from the supplied `Models/SVM.ipynb` starter. It contains both structured-data and image-classification projects suitable for an AI internship portfolio.

## What this project demonstrates

- Loading a built-in, well-documented classification dataset
- Stratified train/test splitting to preserve class balance
- Feature scaling inside a scikit-learn `Pipeline` to prevent data leakage
- Hyperparameter tuning with five-fold cross-validation
- Evaluation with accuracy, a classification report, and a confusion matrix
- Saving a reusable model and predicting from the command line
- Image classification with grayscale handwritten-digit images
- Importing an external digit image for classification

## Project layout

```
.
├── Models/SVM.ipynb              # original learning resource
├── src/
│   ├── data.py                   # dataset utilities
│   ├── train.py                  # training and evaluation entry point
│   ├── predict.py                # flower prediction CLI
│   ├── train_image.py            # handwritten-digit image model training
│   └── predict_image.py          # external image prediction CLI
├── tests/test_project.py         # automated checks
├── requirements.txt
└── artifacts/                    # created after training (not versioned)
```

## Setup

Use Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Train the model

```powershell
python -m src.train
```

The command writes the following reproducible artifacts to `artifacts/`:

- `svm_iris_model.joblib` — fitted scaler + SVM pipeline
- `metrics.json` — selected hyperparameters and held-out test results
- `confusion_matrix.png` — test-set confusion matrix

To use another output folder or seed:

```powershell
python -m src.train --output-dir results --random-state 7
```

## Predict a species

Measurements are in centimetres and follow this order: sepal length, sepal width, petal length, petal width.

```powershell
python -m src.predict --sepal-length 5.1 --sepal-width 3.5 --petal-length 1.4 --petal-width 0.2
```

## Image classification: handwritten digits

The image module trains an SVM to recognize digits from the scikit-learn Digits dataset. Each image is an 8×8 grayscale rendering of a handwritten digit from 0 to 9.

```powershell
python -m src.train_image
```

This creates these additional files in `artifacts/`:

- `svm_digits_image_model.joblib` — trained image-classification pipeline
- `digits_metrics.json` — performance results and selected hyperparameters
- `digits_confusion_matrix.png` — class-level evaluation on the test data
- `digits_sample_predictions.png` — visual grid of classified sample images

To classify your own handwritten digit image, use a clear, tightly cropped PNG or JPG. The image is converted to grayscale and resized to 8×8 automatically.

```powershell
python -m src.predict_image path\to\digit.png
```

For a dark handwritten digit on a white background, add `--invert`:

```powershell
python -m src.predict_image path\to\digit.png --invert
```

## Test

```powershell
python -m unittest discover -s tests -v
```

## Methodology

`StandardScaler` and `SVC` are combined in a pipeline, so scaling is fitted only on the training folds. `GridSearchCV` evaluates linear and RBF SVM variants using stratified five-fold cross-validation and chooses the best configuration by accuracy. Final metrics are reported only on the held-out test set.

## Source data

The flower project uses scikit-learn's built-in [Iris dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html), the same dataset introduced in the supplied notebook. It contains 150 labeled samples across three flower species.

The image project uses scikit-learn's built-in [Digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html), which contains 1,797 grayscale 8×8 images of handwritten digits.
