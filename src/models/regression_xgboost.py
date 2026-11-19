from xgboost.sklearn import XGBRegressor
import xgboost

def make_model():
    model: type[XGBRegressor] = xgboost.XGBRegressor    
    return model
