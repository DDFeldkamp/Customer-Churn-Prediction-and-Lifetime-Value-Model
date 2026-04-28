import numpy as np
import pandas as pd

from config import RANDOM_SEED, N_CUSTOMERS


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate_customer_data(n_customers=N_CUSTOMERS, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)

    customer_id = np.arange(n_customers)

    tenure_days = rng.integers(15, 1500, n_customers)
    monthly_active_days = rng.integers(0, 31, n_customers)
    days_since_last_login = rng.integers(0, 120, n_customers)
    num_sessions = np.maximum(0, rng.normal(25, 12, n_customers)).astype(int)
    avg_session_length = np.maximum(1, rng.normal(18, 8, n_customers))

    support_tickets = rng.poisson(1.2, n_customers)
    num_purchases = rng.poisson(3.0, n_customers)
    total_spend = np.maximum(0, rng.normal(250, 180, n_customers))
    discount_usage = rng.binomial(1, 0.35, n_customers)

    subscription_tier = rng.choice(
        ["basic", "pro", "enterprise"],
        size=n_customers,
        p=[0.55, 0.35, 0.10]
    )

    tier_value = np.select(
        [
            subscription_tier == "basic",
            subscription_tier == "pro",
            subscription_tier == "enterprise"
        ],
        [0.0, 0.5, 1.0]
    )

    churn_score = (
        0.035 * days_since_last_login
        - 0.08 * monthly_active_days
        - 0.015 * num_sessions
        - 0.002 * total_spend
        + 0.30 * support_tickets
        + 0.25 * discount_usage
        - 0.0005 * tenure_days
        - 0.45 * tier_value
        + rng.normal(0, 0.8, n_customers)
    )

    churn_probability = sigmoid(churn_score)
    churned = rng.binomial(1, churn_probability)

    future_90_day_value = (
        25
        + 0.45 * total_spend
        + 8 * num_purchases
        + 3 * monthly_active_days
        + 0.6 * avg_session_length
        + 80 * tier_value
        - 35 * churned
        + rng.normal(0, 35, n_customers)
    )

    future_90_day_value = np.maximum(0, future_90_day_value)

    df = pd.DataFrame({
        "customer_id": customer_id,
        "days_since_last_login": days_since_last_login,
        "monthly_active_days": monthly_active_days,
        "num_sessions": num_sessions,
        "avg_session_length": avg_session_length,
        "support_tickets": support_tickets,
        "num_purchases": num_purchases,
        "total_spend": total_spend,
        "discount_usage": discount_usage,
        "subscription_tier": subscription_tier,
        "tenure_days": tenure_days,
        "churned": churned,
        "future_90_day_value": future_90_day_value
    })

    return df


if __name__ == "__main__":
    df = generate_customer_data()
    df.to_csv("customer_data.csv", index=False)
    print(df.head())