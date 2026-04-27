"""
COVID-19 Data Analysis & Prediction Model

This script loads COVID-19 data, creates a 14-day future death target,
trains a baseline linear regression model, and evaluates performance.
"""

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from sklearn.metrics import mean_squared_error, r2_score


COVID_URL = "https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/owid-covid-data.csv"


def load_covid_data(url: str = COVID_URL) -> pd.DataFrame:
    """Load COVID-19 data from Our World in Data."""
    df = pd.read_csv(url)
    df["date"] = pd.to_datetime(df["date"])
    return df


def clean_covid_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean COVID-19 dataset and keep valid country-level records."""
    df = df.copy()

    # Keep country-level ISO codes only.
    df = df[df["iso_code"].str.len() == 3]

    # Remove countries with very small population.
    df = df[df["population"] >= 1_000_000]

    # Create 14-day future target.
    df["new_deaths_smoothed_2wk"] = (
        df.groupby("iso_code")["new_deaths_smoothed"].shift(-14)
    )

    selected_columns = [
        "iso_code",
        "location",
        "date",
        "population",
        "new_cases_smoothed",
        "new_deaths_smoothed",
        "people_vaccinated_per_hundred",
        "stringency_index",
        "new_deaths_smoothed_2wk",
    ]

    df = df[selected_columns]

    df = df.dropna(
        subset=[
            "new_cases_smoothed",
            "new_deaths_smoothed",
            "new_deaths_smoothed_2wk",
            "population",
        ]
    )

    return df


def split_train_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on 2022 and test on January-June 2023."""
    train = df[(df["date"] >= "2022-01-01") & (df["date"] <= "2022-12-31")]
    test = df[(df["date"] >= "2023-01-01") & (df["date"] <= "2023-06-30")]
    return train, test


def train_model(train: pd.DataFrame):
    """Train a baseline linear regression model."""
    formula = (
        "new_deaths_smoothed_2wk ~ "
        "new_cases_smoothed + new_deaths_smoothed + population"
    )
    model = smf.ols(formula=formula, data=train).fit()
    return model


def evaluate_model(model, test: pd.DataFrame) -> dict:
    """Evaluate model using RMSE and R2."""
    predictions = model.predict(test)
    rmse = np.sqrt(mean_squared_error(test["new_deaths_smoothed_2wk"], predictions))
    r2 = r2_score(test["new_deaths_smoothed_2wk"], predictions)

    return {
        "RMSE": rmse,
        "R2": r2,
    }


def main():
    covid = load_covid_data()
    covid_clean = clean_covid_data(covid)

    train, test = split_train_test(covid_clean)
    model = train_model(train)
    metrics = evaluate_model(model, test)

    print("Model Summary")
    print(model.summary())

    print("\nEvaluation Metrics")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")



if __name__ == "__main__":
    main()
