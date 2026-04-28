import pandas as pd

from sklearn.model_selection import train_test_split

from config import FEATURE_COLUMNS, TARGET_CHURN, TARGET_LTV
from data.generate_data import generate_customer_data
from features.build_features import build_features
from models.churn_model import (
    build_logistic_regression,
    build_random_forest,
    build_gradient_boosting
)
from models.ltv_model import (
    build_ridge_regression,
    build_random_forest_regressor,
    build_gradient_boosting_regressor
)
from evaluation.evaluate_churn import evaluate_churn_model
from evaluation.evaluate_ltv import evaluate_ltv_model


def print_metrics_table(title, metrics):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    for metric, value in metrics.items():
        print(f"{metric:<20}: {value:.4f}")

    print("=" * 60)


def main():
    raw_df = generate_customer_data()
    df = build_features(raw_df)

    x = df[FEATURE_COLUMNS]
    y_churn = df[TARGET_CHURN]
    y_ltv = df[TARGET_LTV]

    x_train, x_test, y_churn_train, y_churn_test = train_test_split(
        x,
        y_churn,
        test_size=0.2,
        random_state=42,
        stratify=y_churn
    )

    _, _, y_ltv_train, y_ltv_test = train_test_split(
        x,
        y_ltv,
        test_size=0.2,
        random_state=42
    )

    churn_models = {
        "Logistic Regression": build_logistic_regression(),
        "Random Forest": build_random_forest(),
        "Gradient Boosting": build_gradient_boosting()
    }

    for name, model in churn_models.items():
        model.fit(x_train, y_churn_train)
        metrics = evaluate_churn_model(model, x_test, y_churn_test)
        print_metrics_table(f"Churn Model: {name}", metrics)

    ltv_models = {
        "Ridge Regression": build_ridge_regression(),
        "Random Forest Regressor": build_random_forest_regressor(),
        "Gradient Boosting Regressor": build_gradient_boosting_regressor()
    }

    for name, model in ltv_models.items():
        model.fit(x_train, y_ltv_train)
        metrics = evaluate_ltv_model(model, x_test, y_ltv_test)
        print_metrics_table(f"LTV Model: {name}", metrics)


if __name__ == "__main__":
    main()