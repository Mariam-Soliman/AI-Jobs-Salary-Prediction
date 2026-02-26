from sklearn.model_selection import GridSearchCV
from src.models.models_registry import models
from src.models.parameters import model_params_dict
from src.models.pipeline import build_pipeline

grid_best_estimators={}

def hyperparams_tuning(X_train,y_train):
    for model in models:
        params=model_params_dict[model]

        pipeline=build_pipeline(models[model])
        grid=GridSearchCV(pipeline,param_grid=params,cv=5,scoring='neg_mean_absolute_error')
        grid.fit(X_train,y_train)

        grid_best_estimators[model]={'estimator':grid.best_estimator_,'params':grid.best_params_,'score':-grid.best_score_}

    return grid_best_estimators