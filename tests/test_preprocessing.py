import unittest

import numpy as np
import pandas as pd

from xgb import FEATURE_COLUMNS, encode_labels, prepare_features


class LoanPredictionPreprocessingTests(unittest.TestCase):
    def test_feature_encoding_aligns_train_and_test(self):
        train_row = {
            "Gender": "Male",
            "Married": "Yes",
            "Dependents": "3+",
            "Education": "Graduate",
            "Self_Employed": None,
            "ApplicantIncome": 5000,
            "CoapplicantIncome": 0,
            "LoanAmount": None,
            "Loan_Amount_Term": 360,
            "Credit_History": 1,
            "Property_Area": "Urban",
        }
        test_row = {
            "Gender": "Female",
            "Married": "No",
            "Dependents": "0",
            "Education": "Not Graduate",
            "Self_Employed": "No",
            "ApplicantIncome": 3000,
            "CoapplicantIncome": 1000,
            "LoanAmount": 100,
            "Loan_Amount_Term": 180,
            "Credit_History": None,
            "Property_Area": "Rural",
        }
        train = pd.DataFrame([train_row], columns=FEATURE_COLUMNS)
        test = pd.DataFrame([test_row], columns=FEATURE_COLUMNS)

        train_matrix, test_matrix = prepare_features(train, test)

        self.assertEqual(train_matrix.shape[1], test_matrix.shape[1])
        self.assertTrue(np.isfinite(train_matrix).all())
        self.assertTrue(np.isfinite(test_matrix).all())

    def test_dependents_plus_suffix_is_parsed_as_numeric(self):
        train = pd.DataFrame([{
            "Gender": "Male",
            "Married": "Yes",
            "Dependents": "3+",
            "Education": "Graduate",
            "Self_Employed": "No",
            "ApplicantIncome": 5000,
            "CoapplicantIncome": 0,
            "LoanAmount": 120,
            "Loan_Amount_Term": 360,
            "Credit_History": 1,
            "Property_Area": "Urban",
        }], columns=FEATURE_COLUMNS)
        test = pd.DataFrame([{
            "Gender": "Male",
            "Married": "No",
            "Dependents": "0",
            "Education": "Graduate",
            "Self_Employed": "No",
            "ApplicantIncome": 2000,
            "CoapplicantIncome": 0,
            "LoanAmount": 80,
            "Loan_Amount_Term": 360,
            "Credit_History": 1,
            "Property_Area": "Rural",
        }], columns=FEATURE_COLUMNS)

        train_matrix, _ = prepare_features(train, test)
        self.assertTrue(np.isfinite(train_matrix).all())

    def test_label_encoding_supports_competition_labels(self):
        labels = encode_labels(pd.Series(["Y", "N", "Y"]))
        np.testing.assert_array_equal(labels, np.array([1, 0, 1], dtype=np.float32))

    def test_label_encoding_rejects_unknown_values(self):
        with self.assertRaises(ValueError):
            encode_labels(pd.Series(["approved"]))


if __name__ == "__main__":
    unittest.main()
