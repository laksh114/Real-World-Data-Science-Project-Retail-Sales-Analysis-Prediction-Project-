import os
import pickle
import json
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
)

# Core ML models
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    AdaBoostClassifier, AdaBoostRegressor
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier, MLPRegressor

# Try tree-boosting libraries
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    import catboost as cb
    HAS_CB = True
except ImportError:
    HAS_CB = False

def detect_task_type(df, target_column):
    """Auto-detects whether the ML problem is Classification or Regression."""
    if target_column not in df.columns:
        return 'classification'
        
    col = df[target_column]
    # Drop NAs for detection
    col = col.dropna()
    
    if len(col) == 0:
        return 'classification'
        
    unique_count = col.nunique()
    
    # Non-numeric columns are always classification
    if not pd.api.types.is_numeric_dtype(col):
        return 'classification'
        
    # Booleans are classification
    if pd.api.types.is_bool_dtype(col) or unique_count <= 2:
        return 'classification'
        
    # Float columns are usually regression unless discrete
    if pd.api.types.is_float_dtype(col):
        if unique_count <= 10:
            return 'classification'
        return 'regression'
        
    # Integer columns: if unique count is low, classify. Otherwise regress.
    if unique_count <= 10 or unique_count < len(df) * 0.05:
        return 'classification'
        
    return 'regression'

def suggest_target_and_task(df):
    """Suggests a target column and auto-detects its task type."""
    if df.empty:
        return None, 'classification'
        
    # Check for common target names
    cols_lower = [c.lower() for c in df.columns]
    target_keywords = ['target', 'survived', 'churn', 'price', 'class', 'label', 'heartdisease', 'math_score', 'revenue']
    
    suggested = df.columns[-1] # fallback to last column
    for keyword in target_keywords:
        for original_col in df.columns:
            if keyword in original_col.lower():
                suggested = original_col
                break
        else:
            continue
        break
        
    task_type = detect_task_type(df, suggested)
    return suggested, task_type

def clean_and_select_features(df, target_column):
    """Automatically drops ID-like columns and returns selected feature names."""
    features = []
    
    # Exclude target
    candidate_cols = [c for c in df.columns if c != target_column]
    
    for col in candidate_cols:
        col_lower = col.lower()
        # Drop ID-like columns
        if 'id' in col_lower or 'key' in col_lower or col_lower == 'index':
            # Check if it has high cardinality (usually IDs have high cardinality)
            if df[col].nunique() > len(df) * 0.5:
                continue
                
        # Drop high cardinality names/text columns
        if pd.api.types.is_string_dtype(df[col]) or pd.api.types.is_object_dtype(df[col]):
            if df[col].nunique() > len(df) * 0.8:
                continue
                
        features.append(col)
        
    if not features:
        # Fallback to keep everything except target
        features = candidate_cols
        
    return features

def get_algorithm_display_name(alg_id):
    """Map algorithm ID to readable name."""
    mapping = {
        'linear_regression': 'Linear Regression',
        'logistic_regression': 'Logistic Regression',
        'decision_tree': 'Decision Tree',
        'random_forest': 'Random Forest',
        'knn': 'K-Nearest Neighbors (KNN)',
        'svm': 'Support Vector Machine (SVM)',
        'naive_bayes': 'Naive Bayes',
        'gradient_boosting': 'Gradient Boosting',
        'adaboost': 'AdaBoost',
        'xgboost': 'XGBoost',
        'lightgbm': 'LightGBM',
        'catboost': 'CatBoost',
        'mlp': 'Neural Network (MLP)'
    }
    return mapping.get(alg_id, alg_id.title().replace('_', ' '))

def train_and_evaluate(df, target_column, features, task_type, search_strategy='quick', selected_algorithms=None, cv_folds=5):
    """
    Trains and compares multiple machine learning models.
    Returns:
        results: list of model performance details
        best_model_name: name of the best performing algorithm
        best_pipeline: the best trained pipeline object
        best_params: hyperparameters of the best model
        feature_importance: list of feature importance dictionary items
    """
    # 1. Drop rows where target is missing
    df_clean = df.dropna(subset=[target_column]).copy()
    
    X = df_clean[features]
    y = df_clean[target_column]
    
    # Convert bool y to int for classification
    if task_type == 'classification' and y.dtype == 'bool':
        y = y.astype(int)
        
    # Split datasets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 2. Define Preprocessor
    numeric_features = X.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='drop'
    )
    
    # 3. Setup models dictionary
    models_dict = {}
    if task_type == 'classification':
        models_dict = {
            'logistic_regression': LogisticRegression(max_iter=1000, random_state=42),
            'decision_tree': DecisionTreeClassifier(random_state=42),
            'random_forest': RandomForestClassifier(random_state=42),
            'knn': KNeighborsClassifier(),
            'svm': SVC(probability=True, random_state=42),
            'naive_bayes': GaussianNB(),
            'gradient_boosting': GradientBoostingClassifier(random_state=42),
            'adaboost': AdaBoostClassifier(random_state=42),
            'mlp': MLPClassifier(max_iter=500, random_state=42)
        }
        if HAS_XGB:
            models_dict['xgboost'] = xgb.XGBClassifier(eval_metric='logloss', random_state=42)
        if HAS_LGB:
            models_dict['lightgbm'] = lgb.LGBMClassifier(verbosity=-1, random_state=42)
        if HAS_CB:
            models_dict['catboost'] = cb.CatBoostClassifier(verbose=0, random_state=42)
    else: # Regression
        models_dict = {
            'linear_regression': LinearRegression(),
            'decision_tree': DecisionTreeRegressor(random_state=42),
            'random_forest': RandomForestRegressor(random_state=42),
            'knn': KNeighborsRegressor(),
            'svm': SVR(),
            'gradient_boosting': GradientBoostingRegressor(random_state=42),
            'adaboost': AdaBoostRegressor(random_state=42),
            'mlp': MLPRegressor(max_iter=500, random_state=42)
        }
        if HAS_XGB:
            models_dict['xgboost'] = xgb.XGBRegressor(random_state=42)
        if HAS_LGB:
            models_dict['lightgbm'] = lgb.LGBMRegressor(verbosity=-1, random_state=42)
        if HAS_CB:
            models_dict['catboost'] = cb.CatBoostRegressor(verbose=0, random_state=42)
            
    # Filter algorithms based on user choice
    if selected_algorithms:
        models_dict = {k: v for k, v in models_dict.items() if k in selected_algorithms}
        
    if not models_dict:
        # Fallback to defaults
        if task_type == 'classification':
            models_dict = {'logistic_regression': LogisticRegression(max_iter=1000, random_state=42)}
        else:
            models_dict = {'linear_regression': LinearRegression()}
            
    # 4. Train and compile baseline results
    results = []
    trained_pipelines = {}
    
    for alg_name, model in models_dict.items():
        try:
            pipeline = Pipeline(steps=[
                ('preprocessor', preprocessor),
                ('model', model)
            ])
            
            # Quick train
            pipeline.fit(X_train, y_train)
            
            # Predict
            preds = pipeline.predict(X_test)
            
            # Compute metrics
            metrics = {}
            if task_type == 'classification':
                metrics['accuracy'] = float(accuracy_score(y_test, preds))
                
                # Check for binary vs multiclass
                num_classes = len(np.unique(y_train))
                avg_type = 'binary' if num_classes <= 2 else 'weighted'
                
                metrics['precision'] = float(precision_score(y_test, preds, average=avg_type, zero_division=0))
                metrics['recall'] = float(recall_score(y_test, preds, average=avg_type, zero_division=0))
                metrics['f1'] = float(f1_score(y_test, preds, average=avg_type, zero_division=0))
                
                # Try ROC-AUC
                try:
                    if hasattr(pipeline, 'predict_proba'):
                        probs = pipeline.predict_proba(X_test)
                        if num_classes <= 2:
                            metrics['roc_auc'] = float(roc_auc_score(y_test, probs[:, 1]))
                        else:
                            metrics['roc_auc'] = float(roc_auc_score(y_test, probs, multi_class='ovr', average='weighted'))
                    else:
                        metrics['roc_auc'] = 0.5
                except Exception:
                    metrics['roc_auc'] = 0.5
                    
                # Store metric score for selection
                metric_score = metrics['f1']
            else: # Regression
                metrics['mae'] = float(mean_absolute_error(y_test, preds))
                metrics['mse'] = float(mean_squared_error(y_test, preds))
                metrics['rmse'] = float(np.sqrt(metrics['mse']))
                metrics['r2'] = float(r2_score(y_test, preds))
                
                # Adjusted R2
                n_samples = len(X_test)
                p_features = len(features)
                if n_samples > p_features + 1:
                    metrics['adj_r2'] = float(1 - (1 - metrics['r2']) * (n_samples - 1) / (n_samples - p_features - 1))
                else:
                    metrics['adj_r2'] = metrics['r2']
                    
                # MAPE (ignore zero targets)
                try:
                    metrics['mape'] = float(mean_absolute_percentage_error(y_test, preds))
                except Exception:
                    metrics['mape'] = 0.0
                    
                # Store metric score for selection
                metric_score = metrics['r2']
                
            results.append({
                'id': alg_name,
                'name': get_algorithm_display_name(alg_name),
                'score': metric_score,
                'metrics': metrics
            })
            trained_pipelines[alg_name] = pipeline
            
        except Exception as e:
            # Log error but don't crash AutoML loop
            print(f"Failed to train {alg_name}: {str(e)}")
            
    if not results:
        raise ValueError("All candidate machine learning models failed to train.")
        
    # Sort results to find best model
    if task_type == 'classification':
        # Best model has highest F1-Score
        results = sorted(results, key=lambda x: x['metrics']['f1'], reverse=True)
    else:
        # Best model has highest R2-Score
        results = sorted(results, key=lambda x: x['metrics']['r2'], reverse=True)
        
    best_alg_id = results[0]['id']
    best_pipeline = trained_pipelines[best_alg_id]
    best_params = {}
    
    # 5. Hyperparameter Tuning (if selected)
    if search_strategy in ['grid', 'random']:
        # Small hyperparameter grids for standard models
        tuning_grids = {
            'random_forest': {
                'model__n_estimators': [50, 100],
                'model__max_depth': [None, 10, 20]
            },
            'gradient_boosting': {
                'model__n_estimators': [50, 100],
                'model__learning_rate': [0.05, 0.1, 0.2]
            },
            'knn': {
                'model__n_neighbors': [3, 5, 7, 9]
            },
            'logistic_regression': {
                'model__C': [0.1, 1.0, 10.0]
            },
            'decision_tree': {
                'model__max_depth': [None, 5, 10, 15]
            }
        }
        
        # Add XGBoost / LightGBM grids if active
        if HAS_XGB:
            tuning_grids['xgboost'] = {
                'model__n_estimators': [50, 100],
                'model__max_depth': [3, 6]
            }
        if HAS_LGB:
            tuning_grids['lightgbm'] = {
                'model__n_estimators': [50, 100],
                'model__learning_rate': [0.05, 0.1]
            }
            
        grid = tuning_grids.get(best_alg_id, {})
        if grid:
            try:
                scoring = 'f1_weighted' if task_type == 'classification' else 'r2'
                
                # Setup tuning search
                if search_strategy == 'grid':
                    search = GridSearchCV(best_pipeline, grid, cv=cv_folds, scoring=scoring, n_jobs=-1)
                else:
                    search = RandomizedSearchCV(best_pipeline, grid, n_iter=5, cv=cv_folds, scoring=scoring, random_state=42, n_jobs=-1)
                    
                # Execute tuning
                search.fit(X_train, y_train)
                best_pipeline = search.best_estimator_
                best_params = {k.replace('model__', ''): v for k, v in search.best_params_.items()}
                
                # Re-evaluate best model
                preds = best_pipeline.predict(X_test)
                tuned_metrics = {}
                if task_type == 'classification':
                    tuned_metrics['accuracy'] = float(accuracy_score(y_test, preds))
                    num_classes = len(np.unique(y_train))
                    avg_type = 'binary' if num_classes <= 2 else 'weighted'
                    tuned_metrics['precision'] = float(precision_score(y_test, preds, average=avg_type, zero_division=0))
                    tuned_metrics['recall'] = float(recall_score(y_test, preds, average=avg_type, zero_division=0))
                    tuned_metrics['f1'] = float(f1_score(y_test, preds, average=avg_type, zero_division=0))
                    try:
                        if hasattr(best_pipeline, 'predict_proba'):
                            probs = best_pipeline.predict_proba(X_test)
                            if num_classes <= 2:
                                tuned_metrics['roc_auc'] = float(roc_auc_score(y_test, probs[:, 1]))
                            else:
                                tuned_metrics['roc_auc'] = float(roc_auc_score(y_test, probs, multi_class='ovr', average='weighted'))
                        else:
                            tuned_metrics['roc_auc'] = 0.5
                    except Exception:
                        tuned_metrics['roc_auc'] = 0.5
                    metric_score = tuned_metrics['f1']
                else:
                    tuned_metrics['mae'] = float(mean_absolute_error(y_test, preds))
                    tuned_metrics['mse'] = float(mean_squared_error(y_test, preds))
                    tuned_metrics['rmse'] = float(np.sqrt(tuned_metrics['mse']))
                    tuned_metrics['r2'] = float(r2_score(y_test, preds))
                    n_samples = len(X_test)
                    p_features = len(features)
                    if n_samples > p_features + 1:
                        tuned_metrics['adj_r2'] = float(1 - (1 - tuned_metrics['r2']) * (n_samples - 1) / (n_samples - p_features - 1))
                    else:
                        tuned_metrics['adj_r2'] = tuned_metrics['r2']
                    try:
                        tuned_metrics['mape'] = float(mean_absolute_percentage_error(y_test, preds))
                    except Exception:
                        tuned_metrics['mape'] = 0.0
                    metric_score = tuned_metrics['r2']
                    
                # Update metrics in list
                for r in results:
                    if r['id'] == best_alg_id:
                        r['score'] = metric_score
                        r['metrics'] = tuned_metrics
                        break
            except Exception as e:
                print(f"Tuning failed, reverting to baseline model. Error: {str(e)}")
                
    # 6. Extract Feature Importance
    preprocessor = best_pipeline.steps[0][1]
    model = best_pipeline.steps[1][1]
    
    try:
        # Get feature names after one-hot encoding
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = features
        
    importances = None
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        # Take absolute value of coefficients
        importances = np.abs(model.coef_)
        if len(importances.shape) > 1: # Multi-class coefficients
            importances = np.mean(importances, axis=0)
            
    feature_importance_list = []
    if importances is not None and len(importances) == len(feature_names):
        for name, imp in zip(feature_names, importances):
            clean_name = name.split('__')[-1] if '__' in name else name
            feature_importance_list.append({
                'feature': clean_name,
                'importance': float(imp)
            })
        feature_importance_list = sorted(feature_importance_list, key=lambda x: x['importance'], reverse=True)
    else:
        # Equal importance fallback if unavailable
        feature_importance_list = [{'feature': f, 'importance': 1.0/len(features)} for f in features]
        
    # 7. Add Confusion Matrix details (if classification)
    if task_type == 'classification':
        try:
            cf = confusion_matrix(y_test, best_pipeline.predict(X_test))
            # Store labels too
            classes = [str(c) for c in np.unique(y_train)]
            for r in results:
                if r['id'] == best_alg_id:
                    r['metrics']['confusion_matrix'] = cf.tolist()
                    r['metrics']['classes'] = classes
                    break
        except Exception:
            pass
            
    # Add Residual residuals for regression models
    if task_type == 'regression':
        try:
            residuals = (y_test - best_pipeline.predict(X_test)).tolist()
            preds_val = best_pipeline.predict(X_test).tolist()
            actuals_val = y_test.tolist()
            for r in results:
                if r['id'] == best_alg_id:
                    r['metrics']['residuals'] = residuals
                    r['metrics']['predictions'] = preds_val
                    r['metrics']['actuals'] = actuals_val
                    break
        except Exception:
            pass
            
    return results, get_algorithm_display_name(best_alg_id), best_pipeline, best_params, feature_importance_list
