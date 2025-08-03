import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import numpy as np

def run_clustering(X, output_dir="outputs/", feature_names=None):
    print("\n🔍 Starting KMeans clustering...")
    os.makedirs(output_dir, exist_ok=True)

    # ---------- Elbow Method ----------
    print("📈 Calculating inertia for Elbow Method...")
    inertias = []
    K_range = range(1, 11)
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        inertias.append(kmeans.inertia_)

    plt.figure()
    plt.plot(K_range, inertias, marker='o')
    plt.title("Elbow Method for Optimal k")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Inertia")
    elbow_path = os.path.join(output_dir, "plots", "elbow_method.png")
    os.makedirs(os.path.dirname(elbow_path), exist_ok=True)
    plt.savefig(elbow_path)
    plt.close()
    print(f"📊 Elbow method plot saved to: {elbow_path}")

    # ---------- Determine Optimal k (Heuristic) ----------
    deltas = np.diff(inertias)
    sec_deltas = np.diff(deltas)
    optimal_k = np.argmin(sec_deltas) + 2  # +2 due to second diff offset
    print(f"🤖 Suggested optimal number of clusters (heuristic): {optimal_k}")

    # ---------- Run final KMeans clustering ----------
    print(f"🔧 Running KMeans with n_clusters={optimal_k}...")
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X)

    # Evaluate clustering using silhouette score
    score = silhouette_score(X, cluster_labels)
    print(f"🧭 KMeans Silhouette Score: {score:.4f}")

    # Save cluster assignments to CSV
    print("💾 Saving cluster assignments...")
    cluster_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
    cluster_df['cluster'] = cluster_labels
    cluster_path = os.path.join(output_dir, "cluster_assignments.csv")
    cluster_df.to_csv(cluster_path, index=False)
    print(f"✅ Cluster assignments saved to: {cluster_path}")

    # Visualize clusters using PCA projection
    print("📊 Reducing dimensions using PCA for visualization...")
    pca = PCA(n_components=2)
    components = pca.fit_transform(X)
    explained = pca.explained_variance_ratio_
    print(f"📊 PCA explained variance: PC1={explained[0]:.2%}, PC2={explained[1]:.2%}")

    plt.figure(figsize=(6, 5))
    plt.scatter(components[:, 0], components[:, 1], c=cluster_labels, cmap='viridis')
    plt.title("KMeans Clusters (PCA Projection)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "plots", "kmeans_clusters.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"🖼️ Cluster plot saved to: {plot_path}")

    # ---------- Domain Insight ----------
    print("\n🧠 Domain Insight:")

    # Show cluster centroids
    centroids = kmeans.cluster_centers_
    print("📍 Cluster centroids (feature means):")
    for i, c in enumerate(centroids):
        print(f"  Cluster {i}: {np.round(c, 2)}")

    # PCA component weights (top contributing features)
    if feature_names is None:
        feature_names = [f'feature_{i}' for i in range(X.shape[1])]

    print("\n📌 Top contributing features to PCA components:")
    for i, comp in enumerate(pca.components_):
        top_idx = np.argsort(np.abs(comp))[::-1][:3]
        top_features = [feature_names[j] for j in top_idx]
        print(f"  PC{i+1}: {top_features}")

    return score