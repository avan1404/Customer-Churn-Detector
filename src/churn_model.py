import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

FEATURE_COLS = [
    "tenure_months",
    "monthly_spend",
    "logins_per_month",
    "support_tickets",
    "late_payments",
    "days_since_last_login",
    "used_discount",
]


def load_and_clean(path="data/customers.csv"):
    df = pd.read_csv(path)

    before = len(df)
    df = df.drop_duplicates(subset="customer_id", keep="first")
    print(f"Removed {before - len(df)} duplicate rows")

    missing = df["monthly_spend"].isna().sum()
    if missing:
        df["monthly_spend"] = (
            df.groupby("plan_type")["monthly_spend"]
            .transform(lambda x: x.fillna(x.median()))
        )
        print(f"Imputed {missing} missing monthly_spend values using plan-type median")

    return df.reset_index(drop=True)


def train_model(df):
    X = df[FEATURE_COLS]
    y = df["churned"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    print(f"\nROC-AUC: {roc_auc_score(y_test, y_proba):.3f}")
    print(classification_report(y_test, y_pred, target_names=["Retained", "Churned"]))
    print("Confusion matrix (rows=actual, cols=predicted):")
    print(confusion_matrix(y_test, y_pred))

    return model, scaler, X_test, y_test


def explain_coefficients(model, feature_cols):
    coefs = pd.DataFrame({
        "feature": feature_cols,
        "coefficient": model.coef_[0],
    })

    coefs["odds_ratio"] = np.exp(coefs["coefficient"])
    coefs["effect"] = np.where(
        coefs["coefficient"] > 0,
        "Increases churn risk",
        "Decreases churn risk",
    )

    coefs = (
        coefs.sort_values("coefficient", key=abs, ascending=False)
        .reset_index(drop=True)
    )

    print("\n--- Churn Drivers (ranked by impact) ---")

    for _, row in coefs.iterrows():
        pct_change = (row["odds_ratio"] - 1) * 100
        direction = "higher" if pct_change > 0 else "lower"

        print(
            f"{row['feature']}: {row['effect']} "
            f"(a 1 std-dev increase changes churn odds by {abs(pct_change):.0f}% {direction})"
        )

    return coefs


def score_customers(model, scaler, df, feature_cols):
    X_all_scaled = scaler.transform(df[feature_cols])

    df = df.copy()
    df["churn_risk_score"] = model.predict_proba(X_all_scaled)[:, 1]

    df["risk_tier"] = pd.cut(
        df["churn_risk_score"],
        bins=[0, 0.3, 0.6, 1.0],
        labels=["Low", "Medium", "High"],
    )

    return df.sort_values("churn_risk_score", ascending=False)


if __name__ == "__main__":
    df = load_and_clean()

    print(f"\nDataset: {len(df)} customers, churn rate: {df['churned'].mean():.1%}")

    model, scaler, X_test, y_test = train_model(df)
    coefs = explain_coefficients(model, FEATURE_COLS)

    scored = score_customers(model, scaler, df, FEATURE_COLS)

    print(f"\nRisk tier breakdown:\n{scored['risk_tier'].value_counts()}")

    print("\nTop 5 customers to prioritize for retention outreach:")
    print(
        scored[
            [
                "customer_id",
                "plan_type",
                "tenure_months",
                "churn_risk_score",
                "risk_tier",
            ]
        ].head()
    )

    joblib.dump(model, "outputs/churn_model.pkl")
    joblib.dump(scaler, "outputs/scaler.pkl")
    scored.to_csv("outputs/scored_customers.csv", index=False)
    coefs.to_csv("outputs/churn_drivers.csv", index=False)

    print("\nSaved model and output files successfully")