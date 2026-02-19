import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.structural import UnobservedComponents

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def run_analysis(df):
    daily = df.resample("D").mean()
    ts = daily["Temperature (C)"].interpolate()

    train_size = int(len(ts) * 0.8)
    ts_train = ts.iloc[:train_size]
    ts_test = ts.iloc[train_size:]
    boundary_dt = ts_train.index[-1]

    print(f"Длина ряда: {len(ts)}, train: {len(ts_train)}, test: {len(ts_test)}")

    if len(ts_test) < 3:
        raise ValueError(f"Тестовая выборка содержит только {len(ts_test)} точек. Необходимо как минимум 3 точки.")

    def metrics_for_regression(y_true, y_pred):
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        return mse, mae, r2

    def print_metrics(name, mse, mae, r2):
        print(f"{name} | Test: MSE={mse:.4f}, MAE={mae:.4f}, R2={r2:.4f}")

    models_info = []

    naive_mean = ts_train.values.mean()

    naive_train_fitted = np.full(len(ts_train), naive_mean)
    naive_test_pred = np.full(len(ts_test), naive_mean)

    mse, mae, r2 = metrics_for_regression(ts_test.values, naive_test_pred)
    print_metrics("Наивная модель", mse, mae, r2)

    models_info.append({
        "name": "Наивная модель",
        "train_fitted": naive_train_fitted,
        "test_pred": naive_test_pred,
        "metrics": (mse, mae, r2),
    })

    if len(ts_train) > 3 * 365:
        seasonal_periods = 365
    elif len(ts_train) > 3 * 7:
        seasonal_periods = 7
    else:
        seasonal_periods = None
    seasonal_mode = "add" if seasonal_periods is not None else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        hw_model = ExponentialSmoothing(
            ts_train,
            trend="add",
            seasonal=seasonal_mode,
            seasonal_periods=seasonal_periods,
            initialization_method="estimated",
        ).fit(optimized=True)


    hw_train_fitted = hw_model.fittedvalues
    hw_test_pred = hw_model.forecast(steps=len(ts_test))

    mse, mae, r2 = metrics_for_regression(ts_test.values, hw_test_pred.values)
    print_metrics("Holt–Winters", mse, mae, r2)

    models_info.append({
        "name": "Holt–Winters",
        "train_fitted": hw_train_fitted.values,
        "test_pred": hw_test_pred.values,
        "metrics": (mse, mae, r2),
    })


    print("UCM (Structural) training...")

    ucm_model = UnobservedComponents(
        ts_train,
        level='local level',
        freq_seasonal=[{'period': 365.25, 'harmonics': 3}],
        autoregressive=1
    ).fit(disp=False)

    ucm_train_fitted = ucm_model.fittedvalues
    ucm_forecast_res = ucm_model.get_forecast(steps=len(ts_test))
    ucm_test_pred = ucm_forecast_res.predicted_mean

    mse, mae, r2 = metrics_for_regression(ts_test.values, ucm_test_pred.values)
    print_metrics("Structural (UCM)", mse, mae, r2)

    models_info.append({
        "name": "Structural (UCM)",
        "train_fitted": ucm_train_fitted.values,
        "test_pred": ucm_test_pred.values,
        "metrics": (mse, mae, r2),
    })

    os.makedirs("results", exist_ok=True)

    plot_data = []
    for info in models_info:
        name = info["name"]
        mse, mae, r2 = info["metrics"]

        test_preds = np.full_like(ts_test.values, np.nan, dtype=float)
        test_preds[:] = info["test_pred"]

        test_errors = ts_test.values - test_preds

        plot_data.append({
            "name": name,
            "metrics": (mse, mae, r2),
            "test_preds": test_preds,
            "test_errors": test_errors,
        })

    fig1, axes1 = plt.subplots(len(plot_data), 1, figsize=(16, 4 * len(plot_data)), sharex=True)
    if len(plot_data) == 1:
        axes1 = [axes1]

    fig1.suptitle(
        "Прогнозы моделей на тестовой выборке (20%)",
        fontsize=16,
        fontweight="bold"
    )

    for ax, data in zip(axes1, plot_data):
        name = data["name"]
        mse, mae, r2 = data["metrics"]
        test_preds = data["test_preds"]

        ax.plot(ts.index, ts.values, label="Весь временной ряд", linewidth=1.0, color='gray', alpha=0.7)

        ax.plot(ts_test.index, ts_test.values, label="Реальные данные (test)", linewidth=2.0, color='red')
        ax.plot(ts_test.index, test_preds, label=f"{name} (предсказание)", linewidth=2.0, linestyle="--")

        ax.axvline(boundary_dt, color="red", linestyle=":", linewidth=2, label="Граница train/test")

        ax.set_title(
            f"{name} | Test: MSE={mse:.4f}, MAE={mae:.4f}, R2={r2:.4f}",
            fontsize=12,
            fontweight="bold"
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=9)

    axes1[-1].set_xlabel("Дата")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig("results/ts_test_prediction_6.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("График прогнозов сохранён в results/ts_test_prediction_6.png")

    fig2, axes2 = plt.subplots(len(plot_data), 1, figsize=(16, 4 * len(plot_data)), sharex=True)
    if len(plot_data) == 1:
        axes2 = [axes2]

    fig2.suptitle(
        "Ошибки моделей на тестовой выборке (реальное - предсказанное)",
        fontsize=16,
        fontweight="bold"
    )

    for ax, data in zip(axes2, plot_data):
        name = data["name"]
        test_errors = data["test_errors"]

        ax.plot(ts_test.index, test_errors, linewidth=2.0, color="purple", label="Ошибка (real - pred)")
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.axvline(boundary_dt, color="red", linestyle=":", linewidth=2, label="Граница train/test")

        ax.set_title(f"{name} — ошибки на тестовой выборке", fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=9)

    axes2[-1].set_xlabel("Дата")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig("results/ts_test_errors_6.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("Графики ошибок сохранены в results/ts_test_errors_6.png")

    plt.figure(figsize=(14, 8))
    plt.plot(ts.index, ts.values, label="Весь временной ряд", linewidth=1.0, color='gray', alpha=0.7)
    plt.plot(ts_test.index, ts_test.values, label="Реальные данные (test)", linewidth=2.5, color='black')

    colors = ['red', 'blue', 'green']
    for i, data in enumerate(plot_data):
        plt.plot(ts_test.index, data["test_preds"],
                 label=f"{data['name']} (pred)",
                 linewidth=2.0,
                 linestyle="--",
                 color=colors[i % len(colors)])

    plt.axvline(boundary_dt, color="red", linestyle=":", linewidth=2, label="Граница train/test")
    plt.title("Сравнение прогнозов всех моделей на тестовой выборке", fontsize=14, fontweight="bold")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/ts_all_models_comparison_6.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("График сравнения всех моделей сохранён в results/ts_all_models_comparison_6.png")
