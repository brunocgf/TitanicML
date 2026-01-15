import pandas as pd

from datetime import date

def mean_imputation(X_train, X_test, num_variables):

    for nv in num_variables:
        m = X_train[nv].mean()
        print(f"The mean for {nv} is: {m}")
        X_train.loc[:,nv] = X_train.loc[:,nv].fillna(m)
        X_test.loc[:,nv] = X_test.loc[:,nv].fillna(m)

    return X_train, X_test

def mean_group_imputation(X_train, X_test, cat_variables, num_variables):

    for nv in num_variables:

        m = X_train.groupby(cat_variables)[nv].mean()
        print(f"Calculating mean for {nv}")

        X_train.loc[:, nv] = X_train.set_index(cat_variables).loc[:, nv].fillna(m).to_list()
        X_test.loc[:, nv] = X_test.set_index(cat_variables).loc[:, nv].fillna(m).to_list()

    return X_train, X_test

def median_group_imputation(X_train, X_test, cat_variables, num_variables):

    for nv in num_variables:

        m = X_train.groupby(cat_variables)[nv].median()
        print(f"Calculating mean for {nv}")

        X_train.loc[:, nv] = X_train.set_index(cat_variables).loc[:, nv].fillna(m).to_list()
        X_test.loc[:, nv] = X_test.set_index(cat_variables).loc[:, nv].fillna(m).to_list()

    return X_train, X_test

def create_submission(lables, predictions, model_name='', spaceship=False):

    today = str(date.today())

    name = today+'_'+model_name+'_'+'submission.csv'

    if spaceship:
        output = pd.DataFrame({'PassengerId': lables, 'Transported': predictions})
    else:
        output = pd.DataFrame({'PassengerId': lables, 'Survived': predictions})

    output.to_csv("./submissions/"+name, index=False)

    print(f"Your model {name} was successfully saved!")