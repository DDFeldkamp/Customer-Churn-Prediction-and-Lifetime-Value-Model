import numpy as np

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_ltv_model(model, x_test, y_test):
    y_pred = model.predict(x_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    return {
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": rmse,
        "r2": r2_score(y_test, y_pred),
    }