import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

train = pd.read_csv("./dataset/fertilizers/train.csv")
test = pd.read_csv("./dataset/fertilizers/test.csv")

for col in train.select_dtypes(include='object'):
    le = LabelEncoder()
    train[col] = le.fit_transform(train[col])
    if col in test.columns:
        test[col] = le.transform(test[col])

X = train.drop(columns=['id', 'Fertilizer Name'])
y = train['Fertilizer Name']
test_index = test['id']
test = test.drop(columns=['id'])

train_x, test_x, train_y, test_y = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=100, min_samples_split=2, random_state=42)
model.fit(train_x, train_y)
y_pred = model.predict(test_x)
# acc = accuracy_score(test_y, y_pred)
# print('Accuracy:', acc)
result = pd.DataFrame(test_index).join(pd.DataFrame(y_pred, columns=['Fertilizer Name']))
result.to_csv('./results/optimal_fertilizer_predictions.csv', index=False)
# print(result)
# preds = [ for i in ]
# print(y_pred)
# https://www.kaggle.com/competitions/playground-series-s5e3/data?select=train.csv
# https://www.kaggle.com/competitions/playground-series-s5e6/data?select=train.csv
# https://www.kaggle.com/competitions/playground-series-s5e3/data?select=train.csv