# not the best for a tabular dataset
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

train = pd.read_csv("./dataset/mental_health_prediction/train.csv")
test = pd.read_csv("./dataset/mental_health_prediction/test.csv")

for col in train.select_dtypes(include=['object']):
    le = LabelEncoder()
    train[col] = le.fit_transform(train[col].astype(str))
    if col in test.columns:
        test[col] = le.transform(test[col].astype(str))

X = train.drop(columns=['Depression','index'])
y = train['Depression']
X_test = test.drop(columns=['index'])
test_index = test['index']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_cnn = X_scaled.reshape( (X_scaled[0], X_scaled[1],1))

X_train, X_val, y_train, y_val = train_test_split(X_cnn, y, test_size=0.2, random_state=42)
model = Sequential([
    Conv1D(filters=32, ker)
])