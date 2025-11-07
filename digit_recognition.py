import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, Normalizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier

df_train = pd.read_csv("./dataset/digit_recognition/train.csv")
df_test = pd.read_csv("./dataset/digit_recognition/test.csv")
X = df_train.drop(columns=['label']).values
df_train_y = df_train['label'].values

scaler = StandardScaler()
df_train_normalized = scaler.fit_transform(X)
df_test_scaled = scaler.transform(df_test)

pca = PCA(n_components=100, random_state=42)
X_pca = pca.fit_transform(df_train_normalized)
test_pca = pca.transform(df_test_scaled)

train_X, test_X, train_y, test_y = train_test_split(X_pca, df_train_y, train_size=0.7, random_state=42)

def using_rf_classifier():
    model = SVC(random_state=42)
    # model = RandomForestClassifier(random_state=42, n_estimators=800, max_depth=50, min_samples_leaf=1, min_samples_split=2, n_jobs=-1, )
    # model.fit(train_X, train_y)
    model.fit(X_pca, df_train_y)
    # model.fit(df_train.drop(columns=['label']), df_train['label'])
    # y_pred = model.predict(test_X)
    # y_pred = model.predict(df_test)
    y_pred = model.predict(test_pca)
    # acc = accuracy_score(y_pred, test_y)
    # print('Random rest Acc:', acc)
    results = pd.DataFrame(df_test.index[0:]+1, columns=['ImageId']).join(pd.DataFrame(y_pred, columns=['Label']))
    results.to_csv("./results/digit_recognition.csv", index=False)
    print(results)
    return

def using_sv_classifier():
    model = SVC(random_state=42)
    # model.fit(train_X, train_y)
    # kernel='rbf', gamma=0.05, C=5
    model.fit(df_train.drop(columns=['label']), df_train['label'])
    # y_pred = model.predict(test_X)
    y_pred = model.predict(df_test)
    acc = accuracy_score(y_pred, test_y)
    print('SVM Acc:', acc)
    results = pd.DataFrame(df_test.index[0:]+1, columns=['ImageId']).join(pd.DataFrame(y_pred, columns=['Label']))
    results.to_csv("./results/digit_recognition.csv", index=False)
    print('success')
    return

def using_gradientboosting_classifier():
    model = GradientBoostingClassifier(random_state=42)
    model.fit(train_X, train_y)
    # kernel='rbf', gamma=0.05, C=5
    # model.fit(df_train.drop(columns=['label']), df_train['label'])
    y_pred = model.predict(test_X)
    # y_pred = model.predict(df_test)
    acc = accuracy_score(y_pred, test_y)
    print('Gradient Acc:', acc)
    # results = pd.DataFrame(df_test.index[0:]+1, columns=['ImageId']).join(pd.DataFrame(y_pred, columns=['Label']))
    # results.to_csv("./results/digit_recognition.csv", index=False)
    # print(results)
    return

# using_sv_classifier()
using_gradientboosting_classifier()
# using_rf_classifier()

# https://www.kaggle.com/competitions/digit-recognizer/submissions