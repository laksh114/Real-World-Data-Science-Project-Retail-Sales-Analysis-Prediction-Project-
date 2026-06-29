import os
import unittest
import pandas as pd
import numpy as np
from utils.automl import suggest_target_and_task, train_and_evaluate, detect_task_type

class TestAutoMLPipeline(unittest.TestCase):
    def setUp(self):
        # Create a small classification dataframe
        np.random.seed(42)
        self.class_df = pd.DataFrame({
            'feature_num1': np.random.normal(size=100),
            'feature_num2': np.random.uniform(size=100),
            'feature_cat': np.random.choice(['A', 'B', 'C'], size=100),
            'target_class': np.random.choice([0, 1], size=100)
        })
        
        # Create a small regression dataframe
        self.reg_df = pd.DataFrame({
            'feature_num1': np.random.normal(size=100),
            'feature_num2': np.random.uniform(size=100),
            'feature_cat': np.random.choice(['A', 'B', 'C'], size=100),
            'target_reg': np.random.normal(size=100) * 10 + 50
        })

    def test_task_type_detection(self):
        # Target class detection should be classification
        self.assertEqual(detect_task_type(self.class_df, 'target_class'), 'classification')
        # Target reg detection should be regression
        self.assertEqual(detect_task_type(self.reg_df, 'target_reg'), 'regression')

    def test_suggest_target(self):
        target, task = suggest_target_and_task(self.class_df)
        self.assertEqual(target, 'target_class')
        self.assertEqual(task, 'classification')

    def test_automl_training_classification(self):
        features = ['feature_num1', 'feature_num2', 'feature_cat']
        results, best_name, pipeline, params, importances = train_and_evaluate(
            df=self.class_df,
            target_column='target_class',
            features=features,
            task_type='classification',
            search_strategy='quick',
            selected_algorithms=['logistic_regression', 'decision_tree']
        )
        self.assertTrue(len(results) > 0)
        self.assertIsNotNone(pipeline)
        self.assertTrue(len(importances) >= len(features))

    def test_automl_training_regression(self):
        features = ['feature_num1', 'feature_num2', 'feature_cat']
        results, best_name, pipeline, params, importances = train_and_evaluate(
            df=self.reg_df,
            target_column='target_reg',
            features=features,
            task_type='regression',
            search_strategy='quick',
            selected_algorithms=['linear_regression', 'decision_tree']
        )
        self.assertTrue(len(results) > 0)
        self.assertIsNotNone(pipeline)
        self.assertIn('r2', results[0]['metrics'])

    def test_feature_engineering_pipeline(self):
        from utils.feature_engineering import (
            apply_label_encoding, apply_one_hot_encoding, apply_standard_scaling,
            apply_min_max_scaling, apply_pca, apply_feature_selection
        )
        
        # Test Label Encoding
        df_le, msg_le = apply_label_encoding(self.class_df, ['feature_cat'])
        self.assertTrue(pd.api.types.is_numeric_dtype(df_le['feature_cat']))
        
        # Test One-Hot Encoding
        df_ohe, msg_ohe = apply_one_hot_encoding(self.class_df, ['feature_cat'])
        self.assertIn('feature_cat_A', df_ohe.columns)
        
        # Test Scaling
        df_std, msg_std = apply_standard_scaling(self.class_df, ['feature_num1'])
        self.assertAlmostEqual(df_std['feature_num1'].mean(), 0, places=5)
        
        df_mm, msg_mm = apply_min_max_scaling(self.class_df, ['feature_num2'])
        self.assertEqual(df_mm['feature_num2'].min(), 0)
        self.assertEqual(df_mm['feature_num2'].max(), 1)
        
        # Test PCA
        df_pca, msg_pca = apply_pca(self.class_df, ['feature_num1', 'feature_num2'], 2)
        self.assertIn('PCA_Component_1', df_pca.columns)
        self.assertIn('PCA_Component_2', df_pca.columns)
        
        # Test Feature Selection
        df_sel, msg_sel = apply_feature_selection(self.class_df, 'target_class', ['feature_num1', 'feature_num2'], 1)
        # Should have dropped one of the numerical features and kept the other
        remaining_num_features = [c for c in ['feature_num1', 'feature_num2'] if c in df_sel.columns]
        self.assertEqual(len(remaining_num_features), 1)

    def test_clustering_pipeline(self):
        from utils.clustering import run_kmeans, run_dbscan, compute_elbow_curve
        
        # Test KMeans
        df_km, sum_km = run_kmeans(self.class_df, ['feature_num1', 'feature_num2'], 3)
        self.assertIn('Cluster', df_km.columns)
        self.assertEqual(sum_km['n_clusters'], 3)
        
        # Test DBSCAN
        df_db, sum_db = run_dbscan(self.class_df, ['feature_num1', 'feature_num2'], 0.5, 3)
        self.assertIn('Cluster', df_db.columns)
        
        # Test Elbow Curve
        k_vals, inertias = compute_elbow_curve(self.class_df, ['feature_num1', 'feature_num2'], 5)
        self.assertEqual(len(k_vals), 5)
        self.assertEqual(len(inertias), 5)

if __name__ == '__main__':
    unittest.main()
