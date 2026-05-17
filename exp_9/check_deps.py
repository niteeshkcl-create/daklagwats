try:
    import catboost
    print(f"CatBoost version: {catboost.__version__}")
except ImportError:
    print("CatBoost NOT installed")

try:
    import optuna
    print(f"Optuna version: {optuna.__version__}")
except ImportError:
    print("Optuna NOT installed")

try:
    import xgboost
    print(f"XGBoost version: {xgboost.__version__}")
except ImportError:
    print("XGBoost NOT installed")

try:
    import lightgbm
    print(f"LightGBM version: {lightgbm.__version__}")
except ImportError:
    print("LightGBM NOT installed")
