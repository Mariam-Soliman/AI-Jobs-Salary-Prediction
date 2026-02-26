from sklearn.linear_model import SGDRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

models={
    'linear regression':SGDRegressor(),
    'decision tree':DecisionTreeRegressor(),
    'random forest':RandomForestRegressor(),
    'xgboost':XGBRegressor()
}