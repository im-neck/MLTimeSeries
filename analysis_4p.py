import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

def run_analysis(df):

    df = df.copy()
    if "Formatted Date" in df.columns:
        df["Formatted Date"] = pd.to_datetime(df["Formatted Date"])
    else:
        if df.index.name == "Formatted Date" or isinstance(df.index, pd.DatetimeIndex):
            df["Formatted Date"] = pd.to_datetime(df.index)
        else:
            raise ValueError("Expected 'Formatted Date' column or DatetimeIndex in input df.")

    target_col = "Temperature (C)"

    df["year"] = df["Formatted Date"].dt.year
    df["month"] = df["Formatted Date"].dt.month
    df["day"] = df["Formatted Date"].dt.day
    df["dayofweek"] = df["Formatted Date"].dt.dayofweek
    df["dayofyear"] = df["Formatted Date"].dt.dayofyear
    df["weekofyear"] = df["Formatted Date"].dt.isocalendar().week.astype(int)
    df["hour"] = df["Formatted Date"].dt.hour
    df["minute"] = df["Formatted Date"].dt.minute

    def add_sin_cos(df, col, max_val):
        df[f"{col}_sin"] = np.sin(2 * np.pi * df[col] / max_val)
        df[f"{col}_cos"] = np.cos(2 * np.pi * df[col] / max_val)

    add_sin_cos(df, "dayofweek", 7)
    add_sin_cos(df, "dayofyear", 365)
    add_sin_cos(df, "month", 12)
    add_sin_cos(df, "hour", 24)

    df_model = df.select_dtypes(include=[np.number]).dropna()

    y = df_model[target_col]
    X = df_model.drop(columns=[target_col])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = RandomForestRegressor(
        n_estimators=300,
        random_state=42
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    mse = mean_squared_error(y_test, pred)
    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)

    print(f"MSE={mse:.3f}, MAE={mae:.3f}, R2={r2:.4f}")

    os.makedirs("results", exist_ok=True)

    importances = pd.Series(model.feature_importances_, index=X.columns)
    top_k = importances.sort_values(ascending=False).head(20)

    plt.figure(figsize=(10, 8))
    sns.barplot(x=top_k.values, y=top_k.index, palette="viridis")
    plt.title("Важность признаков (Random Forest)", fontsize=14)
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/ml_feature_importance_4.png", dpi=300)
    plt.close()

    plt.figure(figsize=(14, 6))
    plt.plot(y_test.values, label="Фактическое", linewidth=1.5)
    plt.plot(pred, label="Предсказанное", linewidth=1.5)
    plt.title(
        f"Регрессия на временных признаках\nRandom Forest | "
        f"Test: MSE={mse:.2f}, MAE={mae:.2f}, R2={r2:.4f}",
        fontsize=14
    )
    plt.xlabel("Индекс наблюдения (в тесте)")
    plt.ylabel("Temperature (C)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/ml_regression_prediction_4.png", dpi=300)
    plt.close()

    print("Графики сохранены:")
    print(" → results/ml_feature_importance_4.png")
    print(" → results/ml_regression_prediction_4.png")
