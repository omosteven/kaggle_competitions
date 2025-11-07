import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.svm import OneClassSVM

df = pd.read_csv("./dataset/credit_card/creditcard.csv")
# print(df.columns)
# print(df.head())
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df)
pca = PCA(n_components=5, random_state=42)
df_pca = pca.fit_transform(df_scaled)
# print(df_scaled)
# model = OneClassSVM(nu=0.1)
model = IsolationForest(contamination=0.001, random_state=42, n_jobs=-1)
y_pred = model.fit_predict(df_pca)
df['anomaly'] = y_pred

anomalies = df[df['anomaly'] == -1]
print('No of anomalies:', len(anomalies))
print('Sample of anomalies:', anomalies[['Time', 'Amount']].tail(20))
# plt.scatter(df_scaled[:,0], df_scaled[:,1], c=y_pred)
# plt.show()

# https://www.kaggle.com/competitions/2025-data-lab-cup-2-cnn-for-object-detection/overview