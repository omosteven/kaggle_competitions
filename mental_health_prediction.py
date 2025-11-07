import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

train = pd.read_csv("./dataset/mental_health_prediction/train.csv")
test = pd.read_csv("./dataset/mental_health_prediction/test.csv")

for col in train.select_dtypes(include=['object']):
    le = LabelEncoder()
    train[col] = le.fit_transform(train[col].astype(str))
    if col in test.columns:
        test[col] = le.transform(test[col].astype(str))

X_train = train.drop(columns=['Depression','index'])
y_train = train['Depression']
X_test = test.drop(columns=['index'])
test_index = test['index']

classifiers = [
    SVC(random_state=42),
    DecisionTreeClassifier(random_state=42),
    LogisticRegression(max_iter=1000, random_state=42),
    RandomForestClassifier(n_estimators=1500, min_samples_split=2, random_state=42, max_depth=50, min_samples_leaf=1)

]
class_names = ['SVM','DT','LR','RF']

def search_best_param():
    param_grid = {
        'n_estimators': [100, 200, 500, 1000, 1500, 2000],
        'max_depth': [10, 50, 90, 130, 170, None],
        'min_samples_split': [2, 5, 8, 11, 14, 17],
        'min_samples_leaf': [1, 2, 3, 4, 5, 6]
    }
    grid_search = GridSearchCV(RandomForestClassifier( random_state=42), param_grid, cv=3, scoring='accuracy')
    grid_search.fit(X_train, y_train)
    print(grid_search.best_params_)

search_best_param()
# for i, model in enumerate(classifiers):
#     model.fit(X_train, y_train)
#     y_pred = model.predict(X_test)
#     scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
#     name = class_names[i]
#     print(f"{name} - Accuracy: {scores.mean():.2f} (+/- {scores.std():.2f})")
# model = RandomForestClassifier(n_estimators=1500, min_samples_split=2, random_state=42, max_depth=50, min_samples_leaf=1)
# model = LogisticRegression(max_iter=4000, random_state=42)
# model.fit(X_train, y_train)
# y_pred = model.predict(X_test)
# # accuracy = accuracy_score(y_pred, y_train)
# y_pred = ['Yes' if i == 1 else 'No' for i in y_pred]
# cross_val_score = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
# # print('accuraxcy', accuracy)
# print('nean:', cross_val_score.mean())
# result = pd.DataFrame(test_index).join(pd.DataFrame(y_pred, columns=['Depression']))
# result.to_csv('./results/mental_health_predictions.csv', index=False)
# print(result)
# print('acc:', result)

# print('pred:', len(y_pred))
# print('act;', len(y_train))