import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score
from sklearn.ensemble import VotingClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.linear_model import  LogisticRegression
from sklearn.impute import SimpleImputer
import numpy as np

train = pd.read_csv("./dataset/titanic/train.csv")
test = pd.read_csv("./dataset/titanic/test.csv")
train_dd = train.drop(columns=['PassengerId', 'Name', 'Ticket', 'Fare'])
test_dd = test.drop(columns=['PassengerId', 'Name', 'Ticket', 'Fare'])

for col in train_dd.select_dtypes(include=['object']):
    le = LabelEncoder()
    le.fit(train_dd[col].astype(str))
    test_dd[col] = test_dd[col].apply(lambda x: x if x in le.classes_ else 'Unknown')
    if 'Unknown' not in le.classes_:
        le.classes_ = np.append(le.classes_, 'Unknown')
    train_dd[col] = le.transform(train_dd[col].astype(str))
    if col in test_dd.columns:
        test_dd[col] = le.transform(test_dd[col].astype(str))


train_dd.fillna(0, inplace=True)
train.fillna(0, inplace=True)
test_dd.fillna(0, inplace=True)
X = train_dd.drop(columns=['Survived'])
y = train_dd['Survived']

params ={
    'n_estimators':[100,200,300, 400, 500, 600],
    # 'learning_rate':[0.01, 0.05, 0.1],
    'max_depth':[3,5,7, 10, 12, 14, 16, 18],
    'min_samples_leaf':[2,4,6, 8, 10, 12]
    # 'min_samples_split': [2,4,6]
    # 'max_depth': [10, 50, 90, 130, 170, None],
    # 'min_samples_split': [2, 5, 8, 11, 14, 17],
    # 'min_samples_leaf': [1, 2, 3, 4, 5, 6]
}

train_x, test_x, train_y, test_y = train_test_split(X, y, train_size=0.7, random_state=42, stratify=y)
# model = HistGradientBoostingClassifier(random_state=42, learning_rate=0.1, max_depth=3, min_samples_leaf=4)
# model = GradientBoostingClassifier(random_state=42, learning_rate=0.01, max_depth=5, min_samples_split=6, n_estimators=300)
# model = RandomForestClassifier(random_state=42, max_depth=18, min_samples_leaf=4, n_estimators=300)
# model.fit(train_x, train_y)
# pred = model.predict(test_x)
# acc = accuracy_score(pred, test_y)
# print('acc:',acc)
# pred = model.predict(test_dd)
# results = pd.DataFrame(test['PassengerId']).join(pd.DataFrame(pred, columns=['Survived']))
# print(results)
# results.to_csv("./results/titanic_prediction.csv", index=False)
# grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid=params, cv=5, scoring='accuracy', n_jobs=1)
# grid.fit(train_x, train_y)
# print('Best params:', grid.best_params_)
# print('Best CV accuracy', grid.best_score_)

ensemble = VotingClassifier(
    estimators=[
        ('gb', GradientBoostingClassifier()),
        ('rf', RandomForestClassifier()),
        ('lr', LogisticRegression(max_iter=1000))
    ],
    voting='soft'
)
ensemble.fit(train_x, train_y)
pred = ensemble.predict(test_x)
# pred = ensemble.predict(test_dd)
# results = pd.DataFrame(test['PassengerId']).join(pd.DataFrame(pred, columns=['Survived']))
# print(results)
# results.to_csv("./results/titanic_prediction.csv", index=False)
acc = accuracy_score(pred, test_y)
print('normal acc:', acc)
# print('CV  accuracy:', cross_val_score(ensemble, train_x, train_y, cv=5).mean())