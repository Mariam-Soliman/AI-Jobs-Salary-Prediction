import numpy as np

model_params_dict={
    'linear regression':{},
    'decision tree':{'model__max_depth':np.arange(1,15,1)},
    'random forest':{'model__max_depth':np.arange(1,15,1),'model__n_estimators':[100,150]},
    'xgboost':{'model__max_depth':np.arange(1,15,1),'model__n_estimators':[50,100]}
    }
   