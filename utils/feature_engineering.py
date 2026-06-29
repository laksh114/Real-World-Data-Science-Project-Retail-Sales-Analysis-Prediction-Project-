import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, f_regression

def apply_label_encoding(df, columns):
    """
    Applies Label Encoding to categorical columns in-place.
    """
    df_new = df.copy()
    encoded_cols = []
    
    for col in columns:
        if col in df_new.columns:
            le = LabelEncoder()
            # Convert nulls to 'Missing' or handle them as a category
            non_nulls = df_new[col].dropna().astype(str)
            le.fit(non_nulls)
            
            # Map values back, leaving NaNs if they were NaN
            df_new[col] = df_new[col].apply(lambda x: le.transform([str(x)])[0] if pd.notnull(x) else np.nan)
            encoded_cols.append(col)
            
    return df_new, f"Applied Label Encoding to columns: {', '.join(encoded_cols)}"

def apply_one_hot_encoding(df, columns):
    """
    Applies One-Hot Encoding to categorical columns.
    """
    df_new = df.copy()
    encoded_cols = [c for c in columns if c in df_new.columns]
    
    if not encoded_cols:
        return df_new, "No columns to One-Hot Encode."
        
    df_new = pd.get_dummies(df_new, columns=encoded_cols, prefix=encoded_cols, dtype=int)
    return df_new, f"Applied One-Hot Encoding to columns: {', '.join(encoded_cols)}"

def apply_standard_scaling(df, columns):
    """
    Standardizes numerical columns (Mean=0, StdDev=1).
    """
    df_new = df.copy()
    scaled_cols = []
    
    for col in columns:
        if col in df_new.columns and pd.api.types.is_numeric_dtype(df_new[col]):
            scaler = StandardScaler()
            # Extract non-null values
            non_null_idx = df_new[col].dropna().index
            if len(non_null_idx) > 0:
                vals = df_new.loc[non_null_idx, [col]]
                df_new.loc[non_null_idx, col] = scaler.fit_transform(vals).flatten()
                scaled_cols.append(col)
                
    return df_new, f"Standard Scaled columns (Mean=0, Std=1): {', '.join(scaled_cols)}"

def apply_min_max_scaling(df, columns):
    """
    Scales numerical columns between 0 and 1.
    """
    df_new = df.copy()
    scaled_cols = []
    
    for col in columns:
        if col in df_new.columns and pd.api.types.is_numeric_dtype(df_new[col]):
            scaler = MinMaxScaler()
            non_null_idx = df_new[col].dropna().index
            if len(non_null_idx) > 0:
                vals = df_new.loc[non_null_idx, [col]]
                df_new.loc[non_null_idx, col] = scaler.fit_transform(vals).flatten()
                scaled_cols.append(col)
                
    return df_new, f"Min-Max Scaled columns (0 to 1): {', '.join(scaled_cols)}"

def apply_pca(df, columns, n_components):
    """
    Performs PCA on numerical columns and replaces or appends component columns.
    """
    df_new = df.copy()
    numeric_cols = [c for c in columns if c in df_new.columns and pd.api.types.is_numeric_dtype(df_new[c])]
    
    if not numeric_cols:
        return df_new, "No numeric columns selected for PCA."
        
    n_components = min(int(n_components), len(numeric_cols))
    if n_components <= 0:
        return df_new, "Invalid number of PCA components."
        
    # Standardize data first for PCA (PCA is sensitive to variances)
    scaler = StandardScaler()
    X = df_new[numeric_cols].fillna(df_new[numeric_cols].median())
    X_scaled = scaler.fit_transform(X)
    
    pca = PCA(n_components=n_components)
    pca_results = pca.fit_transform(X_scaled)
    
    # Drop original columns and add PCA columns
    df_new = df_new.drop(columns=numeric_cols)
    for i in range(n_components):
        col_name = f"PCA_Component_{i+1}"
        df_new[col_name] = pca_results[:, i]
        
    explained_var = sum(pca.explained_variance_ratio_) * 100
    return df_new, f"Applied PCA on {len(numeric_cols)} features. Generated {n_components} components explaining {explained_var:.2f}% variance."

def apply_feature_selection(df, target_col, columns, n_features):
    """
    Selects top K features using SelectKBest (ANOVA F-value).
    """
    df_new = df.copy()
    if target_col not in df_new.columns:
        return df_new, f"Target column '{target_col}' not found."
        
    features = [c for c in columns if c in df_new.columns and c != target_col]
    if not features:
        return df_new, "No feature columns selected for SelectKBest."
        
    n_features = min(int(n_features), len(features))
    if n_features <= 0:
        return df_new, "Invalid number of features to select."
        
    # Check target column type for classification/regression SelectKBest scorer
    is_classification = True
    target_vals = df_new[target_col].dropna()
    if pd.api.types.is_numeric_dtype(target_vals) and len(np.unique(target_vals)) > 10:
        is_classification = False
        
    score_fn = f_classif if is_classification else f_regression
    
    # Simple median imputation for selecting features
    X = df_new[features].fillna(df_new[features].median(numeric_only=True))
    # Fill remaining object/cat NaNs
    for c in X.select_dtypes(include=['object', 'category']).columns:
        X[c] = X[c].fillna(X[c].mode()[0] if not X[c].mode().empty else 'Missing')
        # Simple label encode them for selector
        le = LabelEncoder()
        X[c] = le.fit_transform(X[c].astype(str))
        
    y = df_new[target_col].fillna(df_new[target_col].mode()[0] if not df_new[target_col].mode().empty else 0)
    
    selector = SelectKBest(score_func=score_fn, k=n_features)
    selector.fit(X, y)
    
    selected_indices = selector.get_support(indices=True)
    selected_cols = [features[i] for i in selected_indices]
    
    # Drop columns that were NOT selected (except target and non-engineered columns)
    cols_to_drop = [c for c in features if c not in selected_cols]
    df_new = df_new.drop(columns=cols_to_drop)
    
    return df_new, f"Selected top {n_features} features using SelectKBest: {', '.join(selected_cols)}"
