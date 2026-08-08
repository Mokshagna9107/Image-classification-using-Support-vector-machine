"""Regression checks for the SVM project."""

import tempfile
import unittest
from pathlib import Path

import joblib

from src.data import load_digits_data, load_iris_data
from src.train_image import train_and_evaluate_image
from src.train import train_and_evaluate


class SvmProjectTests(unittest.TestCase):
    def test_dataset_shape(self):
        features, labels, feature_names, target_names = load_iris_data()
        self.assertEqual(features.shape, (150, 4))
        self.assertEqual(labels.shape, (150,))
        self.assertEqual(len(feature_names), 4)
        self.assertEqual(target_names, ["setosa", "versicolor", "virginica"])

    def test_training_creates_reusable_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            metrics = train_and_evaluate(output_dir, random_state=42)

            self.assertGreaterEqual(metrics["test_accuracy"], 0.85)
            self.assertTrue((output_dir / "metrics.json").exists())
            self.assertTrue((output_dir / "confusion_matrix.png").exists())
            model = joblib.load(output_dir / "svm_iris_model.joblib")
            self.assertEqual(len(model.predict([[5.1, 3.5, 1.4, 0.2]])), 1)

    def test_image_dataset_shape(self):
        features, labels, images, target_names = load_digits_data()
        self.assertEqual(features.shape, (1797, 64))
        self.assertEqual(images.shape, (1797, 8, 8))
        self.assertEqual(len(labels), 1797)
        self.assertEqual(target_names, [str(number) for number in range(10)])

    def test_image_training_creates_reusable_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            metrics = train_and_evaluate_image(output_dir, random_state=42)

            self.assertGreaterEqual(metrics["test_accuracy"], 0.93)
            self.assertTrue((output_dir / "digits_metrics.json").exists())
            self.assertTrue((output_dir / "digits_confusion_matrix.png").exists())
            self.assertTrue((output_dir / "digits_sample_predictions.png").exists())
            model = joblib.load(output_dir / "svm_digits_image_model.joblib")
            self.assertEqual(len(model.predict([[0] * 64])), 1)


if __name__ == "__main__":
    unittest.main()
