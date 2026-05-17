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
