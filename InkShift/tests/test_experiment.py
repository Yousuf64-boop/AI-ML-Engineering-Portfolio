import unittest

import numpy as np
from fastapi.testclient import TestClient
from sklearn.datasets import load_digits

from inkshift.api import app
from inkshift.experiment import (
    conformal_cutoff, fit, remap, selective_metrics, split_rows, translate,
)


class Invariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = fit()

    def test_no_shared_rows(self):
        y = load_digits().target
        splits = split_rows(y)
        self.assertEqual([len(s) for s in splits], [1078, 359, 360])
        np.testing.assert_array_equal(np.sort(np.concatenate(splits)), np.arange(len(y)))

    def test_no_wraparound(self):
        x = np.zeros((1, 64))
        x[0, [0, 7]] = 1
        expected = np.zeros_like(x)
        expected[0, 1] = 1
        np.testing.assert_array_equal(translate(x, 1), expected)
        np.testing.assert_array_equal(translate(x, 0.5), (x + expected) * 0.5)
        with self.assertRaises(ValueError):
            translate(x, -0.1)

    def test_mapping_is_reversible(self):
        y = np.arange(10)
        np.testing.assert_array_equal(remap(y), [0, 1, 2, 8, 4, 5, 6, 7, 3, 9])
        np.testing.assert_array_equal(remap(remap(y)), y)

    def test_corrected_rank(self):
        p = np.array([[0.1, 0.9], [0.8, 0.2], [0.4, 0.6], [0.25, 0.75]])
        self.assertEqual(conformal_cutoff(p, [1, 0, 1, 1], 0.4), 0.75)
        self.assertEqual(conformal_cutoff(p, [1, 0, 1, 1], 0.05), 0.0)

    def test_empty_acceptance_and_ties(self):
        p = np.array([[0.5, 0.5]])
        results = selective_metrics(p, np.array([1]), 0.5, 0.9)
        self.assertIsNone(results["accepted_accuracy"])
        self.assertEqual(results["wrong_accepted"], 0)
        self.assertEqual(results["mean_set_size"], 2)
        self.assertEqual(results["coverage"], 1)

    def test_label_bug_changes_only_supervised_measures(self):
        lab = self.lab
        p = lab.classifier.predict_proba(lab.test)
        clean = selective_metrics(p, lab.truth, lab.cutoff, 0.9)
        shifted = selective_metrics(p, remap(lab.truth), lab.cutoff, 0.9)
        for name in ("confidence", "mean_set_size", "accepted"):
            self.assertEqual(clean[name], shifted[name])
        self.assertGreater(clean["accuracy"] - shifted["accuracy"], 0.15)
        self.assertGreater(shifted["wrong_accepted"], clean["wrong_accepted"])

    def test_known_input_fault_increases_separability(self):
        baseline = self.lab.replay(0)
        shifted = self.lab.replay(1)
        self.assertLess(baseline["auc"], 0.65)
        self.assertGreater(shifted["auc"], 0.95)


class Interface(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app).__enter__()
        cls.addClassCleanup(cls.client.__exit__, None, None, None)
        cls.digits = load_digits().data[:40].tolist()

    def test_probability_and_set(self):
        response = self.client.post("/predict", json={"pixels": self.digits[0]})
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertIn(payload["digit"], range(10))
        self.assertTrue(0 <= payload["confidence"] <= 1)
        self.assertIsInstance(payload["prediction_set"], list)

    def test_validation(self):
        for bad in ([0] * 63, [17] * 64, [-0.1] * 64, ["3"] * 64):
            self.assertEqual(self.client.post("/predict", json={"pixels": bad}).status_code, 422)
        small = {"samples": self.digits[:10]}
        self.assertEqual(self.client.post("/monitor", json=small).status_code, 422)

    def test_no_label_leakage(self):
        result = self.client.post("/monitor", json={"samples": self.digits})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["n"], 40)
        self.assertNotIn("accuracy", result.json())
        self.assertTrue(0 <= result.json()["domain_auc"] <= 1)
