# This is a sample Python script.

# Press ⌃R to execute it or replace it with your code.
# Press Double ⇧ to search everywhere for classes, files, tool windows, actions, and settings.


def print_hi(name):
    # Use a breakpoint in the code line below to debug your script.
    print(f'Hi, {name}')  # Press ⌘F8 to toggle the breakpoint.


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    print_hi('PyCharm')

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
one_hot_df = pd.DataFrame(one_hot_encoded,
                          columns=encoder.get_feature_names_out(categorical_columns))

df_sklearn_encoded = p

# categorical_columns = train.select_dtypes(include=['object']).columns.tolist()
# encoder = OneHotEncoder(sparse_output=False)
# one_hot_encoded = encoder.fit_transform(train[categorical_columns])
# one_hot_df = df.DataFrame(one_hot_encoded, columns=encoder.get_feature_names_out(categorical_columns))
# df_encoded = df.concat([train, one_hot_df], axis=1)
# df_encoded = df_encoded.drop(categorical_columns, axis=1)
# print(df_encoded)