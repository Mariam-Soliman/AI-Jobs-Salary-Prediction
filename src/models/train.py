from src.models.pipeline import build_pipeline
from src.data.split import split_data
from sklearn.metrics import mean_absolute_error
from src.models.models_registry import models

def train_model(X_train,y_train):
    X_train,X_validate,y_train,y_validate=split_data(X_train,y_train)

    model_score={}

    for name,model in models.items():
        pipeline=build_pipeline(model)
        pipeline.fit(X_train,y_train)
        train_error=mean_absolute_error(y_train,pipeline.predict(X_train))
        validate_error=mean_absolute_error(y_validate,pipeline.predict(X_validate))
        model_score[name]={'train error':train_error,'validate error':validate_error}
        
    return model_score