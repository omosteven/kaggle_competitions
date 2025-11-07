import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
# import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import silhouette_score

customers = pd.read_csv("./dataset/mall_customer/Mall_Customers.csv")
customers_dd = customers.drop(columns=['CustomerID'])

# transform characters to number encoding
for col in customers_dd.select_dtypes(include=['object']):
    le = LabelEncoder()
    customers_dd[col] = le.fit_transform(customers_dd[col])

scaler = StandardScaler()
customers_dd = scaler.fit_transform(customers_dd)

# inertial = []
# sil =[]
# K_range = range(2,11)
# for k in K_range:
#     km = KMeans(n_clusters=k, random_state=42, n_init=10)
#     labels = km.fit_predict(customers_dd)
#     inertial.append(km.inertia_)
#     sil.append(silhouette_score(customers_dd, labels))

# plt.figure(figsize=(12,4))
# plt.subplot(1,2,1)
# plt.plot(K_range, inertial, '-o')
# plt.xlabel('k')
# plt.ylabel('Inertia (sum squared distances)')
# plt.title('Elbow method')
#
# plt.subplot(1,2,2)
# plt.plot(K_range, sil, '-o')
# plt.xlabel('k')
# plt.ylabel('Silhouette score')
# plt.title('Silhouette score')
# plt.tight_layout()

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
y_kmeans = kmeans.fit_predict(customers_dd)


pca = PCA(n_components=2, n_oversamples=200, random_state=42)
customers_dd_pca = pca.fit_transform(customers_dd)

# plt.subplot(1,2,2)
plt.scatter(customers_dd_pca[:,0], customers_dd_pca[:,1], c=y_kmeans)
plt.title(f'Means clusters k=2 visualized by PCA(2)')
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.legend('cluster')
plt.tight_layout()

plt.show()
print(customers_dd)

# https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python/data