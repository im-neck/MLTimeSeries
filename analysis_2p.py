import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose


def run_analysis(df):
    os.makedirs("results", exist_ok=True)

    daily = df.resample("D").mean().interpolate()

    result = seasonal_decompose(daily["Temperature (C)"], model="additive", period=365)

    fig, axes = plt.subplots(3, 1, figsize=(12, 8))

    result.observed.plot(ax=axes[0], title="Исходные данные", color='blue')
    axes[0].set_ylabel('Температура (°C)')

    result.trend.plot(ax=axes[1], title="Тренд", color='orange')
    axes[1].set_ylabel('Температура (°C)')

    result.seasonal.plot(ax=axes[2], title="Сезонность", color='green')
    axes[2].set_ylabel('Температура (°C)')
    axes[2].set_xlabel('Дата')

    plt.tight_layout()

    plt.savefig("results/ts_seasonal_decomposition_2.png", dpi=300, bbox_inches='tight')
    plt.close()

    print("Анализ завершен.")
    print("График сохранен в results/ts_seasonal_decomposition_2.png")

