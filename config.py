RANDOM_SEED = 42
N_CUSTOMERS = 100_000

TARGET_CHURN = "churned"
TARGET_LTV = "future_90_day_value"

FEATURE_COLUMNS = [
    "days_since_last_login",
    "monthly_active_days",
    "num_sessions",
    "avg_session_length",
    "support_tickets",
    "num_purchases",
    "total_spend",
    "discount_usage",
    "tenure_days",
    "subscription_tier_basic",
    "subscription_tier_pro",
    "subscription_tier_enterprise",
]