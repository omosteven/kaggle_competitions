from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
# from lightgbm import LGBMClassifier
import pandas as pd

train_dd = pd.read_csv("./dataset/rainfall/train.csv")
test_dd = pd.read_csv("./dataset/rainfall/test.csv")
# 'winddirection','windspeed','mintemp', 'pressure', 'maxtemp', 'dewpoint', 'temparature', 'humidity', 'sunshine', 'cloud'
train_X = train_dd.drop(columns=['id', 'rainfall', 'day',])
train_y = train_dd['rainfall']

test_X = test_dd.drop(columns=['id', 'day', ])

x_train, x_test, y_train, y_test = train_test_split(train_X, train_y, train_size=0.7, random_state=42, stratify=train_y)
print(train_dd)
model = RandomForestClassifier(n_estimators=400, random_state=42, min_samples_split=2,  min_samples_leaf=9)
model.fit(x_train, y_train)
# importances = pd.Series(model.feature_importances_, index=train_X.columns)
# importances.nlargest(15).plot(kind='barh')
# plt.show()
y_pred = model.predict(x_test)
acc = accuracy_score(y_pred, y_test)
# scores = cross_val_score(model, train_X, train_y, scoring='accuracy')
# test_pred = model.predict(test_X)
print('accuracy', acc)
# print('kfold cross-validation:', scores)
# print(train_X.info())
# print(train_X.describe())
# print(train_X.isnull().sum())

# result = pd.DataFrame(test_dd['id']).join(pd.DataFrame(test_pred, columns=['rainfall']))
# result.to_csv('./results/rainfall_binary_prediction.csv', index=False)