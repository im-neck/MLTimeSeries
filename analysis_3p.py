import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller

#p-value: 0.013

def run_analysis(df):
    os.makedirs("results", exist_ok=True)

    daily = df.resample("D").mean()
    ts = daily["Temperature (C)"].interpolate()

    def check_stationarity(series, title):
        series = series.dropna()  # важно!
        print(f"\n===== ADF TEST for {title} =====")
        result = adfuller(series, autolag='AIC')
        print(f"ADF statistic: {result[0]:.4f}")
        print(f"p-value: {result[1]:.4f}")
        print("Stationary" if result[1] < 0.05 else "NOT stationary")

    fig, axes = plt.subplots(4, 1, figsize=(12, 16))

    axes[0].plot(ts)
    axes[0].set_title("Исходный ряд (температура)")
    axes[0].grid(True)

    check_stationarity(ts, "Original series")

    min_val = ts.min()
    eps = 1e-6

    if min_val <= 0:
        shift = -min_val + eps
    else:
        shift = eps

    ts_for_log = ts + shift

    print(f"\nМинимальное исходное значение: {min_val:.4f}")
    print(f"Используем shift = {shift:.6f} для логарифмирования")

    ts_log = np.log(ts_for_log)

    axes[1].plot(ts_log)
    axes[1].set_title("Логарифмированный (со сдвигом) ряд")
    axes[1].grid(True)

    check_stationarity(ts_log, "Log-transformed series")

    ts_log_diff = ts_log.diff()

    axes[2].plot(ts_log_diff)
    axes[2].set_title("Логарифм + первое дифференцирование")
    axes[2].grid(True)

    check_stationarity(ts_log_diff, "Log + 1st difference")

    ts_log_diff2 = ts_log_diff.diff()

    axes[3].plot(ts_log_diff2)
    axes[3].set_title("Логарифм + 2-е дифференцирование")
    axes[3].grid(True)

    check_stationarity(ts_log_diff2, "Log + 2nd difference")

    plt.tight_layout()
    plt.savefig("results/ts_stationarity_analysis_3.png", dpi=300, bbox_inches="tight")

    plt.close()
