from sklearn.metrics import mean_absolute_error
import joblib
import os
from datetime import datetime
def test_model(grid_best_estimators,X_test,y_test):
    model_score={}
    for key,value in grid_best_estimators.items():
        y_hat=value['estimator'].predict(X_test)
        score=mean_absolute_error(y_hat,y_test)
        model_score[key]=score
    # find key for min score
    min_key = min(model_score, key=model_score.get)
    saved_models_path=os.getenv('models_dir')
    joblib.dump(grid_best_estimators[min_key]['estimator'],os.path.join(saved_models_path,f'bestmodel{datetime.now().strftime("%H%M")}'))
    return  (min_key,model_score[min_key])