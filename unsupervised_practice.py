from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.datasets import make_blobs
from sklearn.decomposition import PCA
from sklearn.datasets import load_iris
from sklearn.manifold import TSNE
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

import scipy.cluster.hierarchy as sch
import matplotlib.pyplot as plt

X, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.6, random_state=42)
def kmeans_clustering():
    kmeans = KMeans(n_clusters=4)
    y_kmeans = kmeans.fit_predict(X)
    plt.scatter(X[:,0], X[:,1], c=y_kmeans)
    plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], c='red', marker='x')
    plt.show()

def dbscan_clustering():
    db = DBSCAN(eps=0.3, min_samples=4)
    y_db = db.fit_predict(X)
    plt.scatter(X[:,0], X[:,1], c=y_db)
    plt.show()

# dbscan_clustering()
def agglomerative_clustering():
    plt.figure(figsize=(10,5))
    dendrogram = sch.dendrogram(sch.linkage(X, method='ward'))
    plt.show()
    hc = AgglomerativeClustering(n_clusters=4, metric='euclidean', linkage='ward')
    y_hc = hc.fit_predict(X)
    print(y_hc)

# agglomerative_clustering()

def pca_dimensionality():
    X = load_iris().data
    pca = PCA(n_components=3)
    X_reduced = pca.fit_transform(X)
    print('original:', X)
    print('reduced:', X_reduced)
    plt.scatter(X_reduced[:,0], X_reduced[:,1])
    plt.scatter(X[:,0], X[:,1])
    plt.show()

def  tsne_dimensionality():
    tsne = TSNE(n_components=2, perplexity=30)
    X_embedded = tsne.fit_transform(X)
    plt.scatter(X_embedded[:,0], X_embedded[:,1])
    plt.show()

# tsne_dimensionality()
# pca_dimensionality()
def isolation_forest_anomaly():
    iso = IsolationForest(contamination=0.1)
    y_pred = iso.fit_predict(X)
    plt.scatter(X[:,0], X[:,1], c=y_pred)
    plt.show()
# isolation_forest_anomaly()
def oneclassvm_outlier():
    svm = OneClassSVM(nu=0.1, kernel='rbf', gamma=0.1)
    y_pred = svm.fit_predict(X)
    print(y_pred)
    plt.scatter(X[:,0], X[:,1], c=y_pred)
    plt.show()
# oneclassvm_outlier()