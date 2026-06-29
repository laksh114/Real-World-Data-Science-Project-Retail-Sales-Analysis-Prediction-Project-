import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

def preprocess_clustering_data(df, features):
    """
    Fills numerical missing values with median and scales features.
    """
    numeric_features = [f for f in features if f in df.columns and pd.api.types.is_numeric_dtype(df[f])]
    if not numeric_features:
        raise ValueError("Clustering requires at least one numerical feature.")
        
    X = df[numeric_features].copy()
    
    # Preprocessing Pipeline
    imputer = SimpleImputer(strategy='median')
    scaler = StandardScaler()
    
    X_clean = imputer.fit_transform(X)
    X_scaled = scaler.fit_transform(X_clean)
    
    return X_scaled, numeric_features

def run_kmeans(df, features, n_clusters=3):
    """
    Fits K-Means clustering and adds cluster labels to the dataframe.
    """
    n_clusters = int(n_clusters)
    X_scaled, numeric_features = preprocess_clustering_data(df, features)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
    labels = kmeans.fit_predict(X_scaled)
    
    df_result = df.copy()
    df_result['Cluster'] = labels
    
    # Calculate silhouette score or inertia
    inertia = float(kmeans.inertia_)
    
    summary = {
        'algorithm': 'K-Means',
        'n_clusters': n_clusters,
        'inertia': inertia,
        'features': numeric_features,
        'cluster_counts': pd.Series(labels).value_counts().to_dict()
    }
    
    return df_result, summary

def run_dbscan(df, features, eps=0.5, min_samples=5):
    """
    Fits DBSCAN clustering and adds cluster labels (including -1 for noise) to dataframe.
    """
    eps = float(eps)
    min_samples = int(min_samples)
    X_scaled, numeric_features = preprocess_clustering_data(df, features)
    
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(X_scaled)
    
    df_result = df.copy()
    df_result['Cluster'] = labels
    
    unique_labels = set(labels)
    n_clusters = len(unique_labels) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)
    
    summary = {
        'algorithm': 'DBSCAN',
        'eps': eps,
        'min_samples': min_samples,
        'n_clusters': n_clusters,
        'noise_points': n_noise,
        'features': numeric_features,
        'cluster_counts': pd.Series(labels).value_counts().to_dict()
    }
    
    return df_result, summary

def compute_elbow_curve(df, features, max_k=10):
    """
    Computes KMeans inertia for K values from 1 to max_k.
    """
    try:
        X_scaled, _ = preprocess_clustering_data(df, features)
    except Exception:
        return [], []
        
    k_values = list(range(1, min(max_k + 1, len(df))))
    inertias = []
    
    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
        kmeans.fit(X_scaled)
        inertias.append(float(kmeans.inertia_))
        
    return k_values, inertias
