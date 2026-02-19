import os
import warnings
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.structural import UnobservedComponents


def run_analysis(df):
    ts = df.resample("D").mean()["Temperature (C)"].interpolate()
    print(f"Данные загружены. Всего точек: {len(ts)}")

    def calculate_and_print_metrics(y_true, y_pred, name):

        mask = ~np.isnan(y_pred)
        y_true_clean = y_true[mask]
        y_pred_clean = y_pred[mask]

        mse = mean_squared_error(y_true_clean, y_pred_clean)
        mae = mean_absolute_error(y_true_clean, y_pred_clean)
        r2 = r2_score(y_true_clean, y_pred_clean)

        print(f"{name: <25} | MSE={mse:.2f}, MAE={mae:.2f}, R2={r2:.4f}")
        return mse, mae, r2

    results = {}

    mean_val = ts.mean()
    naive_pred = np.full(len(ts), mean_val)

    calculate_and_print_metrics(ts.values, naive_pred, "Наивная (Mean)")
    results["Naive"] = naive_pred


    print(f"Обучение Holt-Winters (period={365})...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        hw_model = ExponentialSmoothing(
            ts,
            trend="add",
            seasonal="add",
            seasonal_periods=365,
            initialization_method="estimated"
        ).fit(optimized=True)

    hw_pred = hw_model.fittedvalues
    calculate_and_print_metrics(ts.values, hw_pred.values, "Holt-Winters")
    results["HoltWinters"] = hw_pred.values

    print("Обучение UCM (Structural)...")
    ucm_model = UnobservedComponents(
        ts,
        level='local level',
        freq_seasonal=[{'period': 365.25, 'harmonics': 5}]
    ).fit(disp=False)

    ucm_pred = ucm_model.fittedvalues
    calculate_and_print_metrics(ts.values, ucm_pred.values, "Structural (UCM)")
    results["UCM"] = ucm_pred.values

    os.makedirs("results", exist_ok=True)

    plt.figure(figsize=(16, 8))

    plt.plot(ts.index, ts.values, label="Реальные данные", color="black", alpha=0.4, linewidth=3)
    plt.plot(ts.index, results["Naive"], label="Naive", linestyle="--", color="green", alpha=0.7)
    plt.plot(ts.index, results["HoltWinters"], label="Holt-Winters", color="blue", linewidth=1.2, alpha=0.8)
    plt.plot(ts.index, results["UCM"], label="Structural UCM", color="red", linestyle="-", linewidth=1.2, alpha=0.8)

    plt.title("Предсказание моделей на всех данных (In-Sample Prediction)", fontsize=16)
    plt.xlabel("Дата")
    plt.ylabel("Температура")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/ts_all_data_prediction_5.png", dpi=300)
    plt.close()

    plt.figure(figsize=(16, 6))

    err_naive = ts.values - results["Naive"]
    err_hw = ts.values - results["HoltWinters"]
    err_ucm = ts.values - results["UCM"]

    plt.plot(ts.index, err_naive, label="Naive Error", linestyle=":", alpha=0.3)
    plt.plot(ts.index, err_hw, label="Holt-Winters Error", color="blue", linewidth=1, alpha=0.6)
    plt.plot(ts.index, err_ucm, label="UCM Error", color="red", linewidth=1, alpha=0.6)

    plt.axhline(0, color="black", linewidth=1.5)
    plt.title("График ошибок (Residuals): Реальность - Предсказание", fontsize=14)
    plt.xlabel("Дата")
    plt.ylabel("Разница (градусы)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/ts_residuals_analysis_5.png", dpi=300)
    plt.close()

    print("\nГрафики сохранены:")
    print("1. results/ts_all_data_prediction_5.png (Сравнение линий)")
    print("2. results/ts_residuals_analysis_5.png (График ошибок)")
