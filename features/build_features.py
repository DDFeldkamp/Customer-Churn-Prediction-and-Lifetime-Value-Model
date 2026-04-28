import pandas as pd


def build_features(df):
    df = df.copy()

    df = pd.get_dummies(
        df,
        columns=["subscription_tier"],
        prefix="subscription_tier"
    )

    expected_tiers = [
        "subscription_tier_basic",
        "subscription_tier_pro",
        "subscription_tier_enterprise"
    ]

    for col in expected_tiers:
        if col not in df.columns:
            df[col] = 0

    df["sessions_per_active_day"] = (
        df["num_sessions"] / (df["monthly_active_days"] + 1)
    )

    df["spend_per_purchase"] = (
        df["total_spend"] / (df["num_purchases"] + 1)
    )

    return df