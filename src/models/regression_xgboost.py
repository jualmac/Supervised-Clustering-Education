from xgboost.sklearn import XGBRegressor
import xgboost

def make_regressor():
    """
    Instanciate XGBoost with default or best parameters;
    """
    model: type[XGBRegressor] = XGBRegressor()    
    return model

def evaluate_regression(): # Returns a metric dictionary;
    pass

def tune_regressor(): # Optuna with GroupKFold -> Returns best parameters;
    pass
