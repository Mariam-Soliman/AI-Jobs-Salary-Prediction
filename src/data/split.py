from sklearn.model_selection import train_test_split

def split_data(X,y,test_size=0.2):

    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=test_size,random_state=42)
    return X_train,X_test,y_train,y_test