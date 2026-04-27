# COVID-19 Data Analysis & Prediction Model

A Python data analysis project that explores COVID-19 death trends across countries using real-world public datasets. The project cleans, transforms, and combines COVID-19 data with country-level development indicators, then builds regression models to predict future COVID-19 deaths.

## Project Overview

This project uses data from Our World in Data and the World Bank to analyze COVID-19 trends across multiple countries. The main goal is to predict smoothed COVID-19 deaths two weeks into the future using historical COVID metrics and country-level features.

The project demonstrates:

- Data cleaning and preprocessing
- Working with real-world time-series data
- Merging datasets from multiple sources
- Feature engineering
- Linear regression modeling
- Model evaluation using RMSE and R²
- Data visualization and interpretation

## Datasets

### 1. Our World in Data COVID-19 Dataset

Contains daily COVID-19 data by country, including cases, deaths, vaccinations, testing, and population information.

Example source:

```text
https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/owid-covid-data.csv
```

### 2. World Bank Dataset

Contains country-level indicators such as population, income, health, or development-related metrics.

The World Bank dataset is used to add additional country-level context to the COVID-19 data.

## Key Features

The project includes the following steps:

1. Load COVID-19 and World Bank datasets
2. Clean and filter valid country records
3. Remove regional aggregate rows
4. Filter out countries with population below 1 million
5. Create a 14-day future prediction target
6. Merge datasets using ISO country codes
7. Train regression models on 2022 data
8. Test model performance on January–June 2023 data
9. Evaluate performance using RMSE and R²
10. Visualize model results and important trends

## Tools & Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Statsmodels
- Scikit-learn
- Jupyter Notebook

## Project Structure

```text
covid19-prediction-project/
│
├── data/
│   └── README.md
│
├── notebooks/
│   └── covid19_prediction_model.ipynb
│
├── reports/
│   └── figures/
│
├── src/
│   └── covid_model.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/TonyB1111/covid19-prediction-project.git
cd covid19-prediction-project
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

Windows:

```bash
venv\Scripts\activate
```

Mac/Linux:

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the notebook

```bash
jupyter notebook notebooks/covid19_prediction_model.ipynb
```

Or run the Python script:

```bash
python src/covid_model.py
```

## Author

Tri Minh Bui

California State University, Fullerton
