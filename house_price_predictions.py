# This is a Regression Task
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import normalize, OneHotEncoder, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV

test_csv = "./dataset/house_prices/test.csv"
train_csv = "./dataset/house_prices/train.csv"
print('got here')
test_df = pd.read_csv(test_csv)
train_df = pd.read_csv(train_csv).drop(columns=['Id'])
test_Ids = test_df['Id']
test_df = test_df.drop(columns=['Id'])

train_df.fillna(-1, inplace=True)
test_df.fillna(-1, inplace=True)

# def search_best_param():
#     param_grid = {
#         'n_estimators': [100, 200, 500, 1000, 1500, 2000],
#         'max_depth': [10, 50, 90, 130, 170, None],
#         'min_samples_split': [2, 5, 8, 11, 14, 17],
#         'min_samples_leaf': [1, 2, 3, 4, 5, 6]
#     }
#     grid_search = GridSearchCV(RandomForestRegressor( random_state=42), param_grid, cv=3, scoring='neg_mean_squared_error')
#     grid_search.fit(X_train, y_train)
#     print(grid_search.best_params_)

for col in train_df.select_dtypes(include=['object']):
    le = LabelEncoder()
    train_df[col] = le.fit_transform(train_df[col].astype(str))
    if col in test_df.columns:
        test_df[col] = test_df[col].astype(str).map(lambda s: le.transform([s])[0] if s in le.classes_ else -1)

X_train = train_df.values[:1459,:79]
y_train = train_df['SalePrice'].values[:1459]
X_test = test_df.values[:1459,:79]

# print(test_df['MiscFeature'])
model = RandomForestRegressor(n_estimators=2500, max_depth=50, random_state=42, min_samples_leaf=1, min_samples_split=2)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)
scores = cross_val_score(model, X_train, y_train, scoring='neg_mean_squared_error', cv=5)
rmse_scores = np.sqrt(-scores)
print("CV RMSE:", rmse_scores.mean())
print("CV Std:", rmse_scores.std())
print("Mean SalePrice:", y_train.mean())

result_data = pd.DataFrame(test_Ids,  columns=['Id']).join(pd.DataFrame(y_pred,  columns=['SalePrice']))
result_data.to_csv('./output.csv', index=False)
# print(result_data)
# 11520396723.204012
# search_best_param()

# CV RMSE: 29772.86166305961
# CV Std: 4043.642738182395
# Mean SalePrice: 180944.10281014393