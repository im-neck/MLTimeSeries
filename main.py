import os
import pandas as pd
import analysis_2p
import analysis_3p
import analysis_4p
import analysis_5p
import analysis_6p


def main():
    df = pd.read_csv("processed_weather.csv")
    df["Formatted Date"] = pd.to_datetime(df["Formatted Date"])
    df = df.set_index("Formatted Date")

    os.makedirs("results", exist_ok=True)

    print("Starting analysis pipeline...")

    print("\n=== Running Seasonal Decomposition Analysis (2p) ===")
    analysis_2p.run_analysis(df)

    print("\n=== Running Stationarity Analysis (3p) ===")
    analysis_3p.run_analysis(df)

    print("\n=== Running Machine Learning Analysis (4p) ===")
    analysis_4p.run_analysis(df)

    print("\n=== Running Time Series Models Comparison (5p) ===")
    analysis_5p.run_analysis(df)

    print("\n=== Running Train/Test Split Analysis (6p) ===")
    analysis_6p.run_analysis(df)
    print("\nAll analyses completed successfully!")


if __name__ == "__main__":
    main()
