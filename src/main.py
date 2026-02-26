from src.data.load import load_data
from src.data.split import split_data
from src.models.train import train_model
from src.models.tuning import hyperparams_tuning
from src.models.test import test_model

X,y=load_data()
X_train,X_test,y_train,y_test=split_data(X,y)
models_scores=train_model(X_train,y_train)
best_models_params=hyperparams_tuning(X_train,y_train)
best_model,best_score=test_model(best_models_params,X_test,y_test)