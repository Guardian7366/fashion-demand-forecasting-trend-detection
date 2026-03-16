# Fashion Demand Forecasting & Trend Detection

A machine learning pipeline that forecasts **weekly fashion demand** and detects **category-level trends** using real historical retail data.

The system analyzes millions of transactions and produces predictions such as:

- expected sales for each clothing category next week
- categories that are **rising**, **stable**, or **falling**
- rankings of categories with the highest expected demand

This project demonstrates how historical retail data can be transformed into **actionable demand forecasting and trend analytics** using machine learning.

---

# Project Overview

Fashion retail operates in a highly dynamic environment where demand patterns change quickly. Retailers need systems capable of answering questions like:

- Which categories will sell the most next week?
- Which categories are gaining momentum?
- Which categories are losing popularity?

This project builds a **complete forecasting pipeline** that transforms raw transaction data into predictive insights.

The system includes:

1. Data ingestion and preprocessing
2. Weekly demand aggregation
3. Feature engineering for time series modeling
4. Demand forecasting using gradient boosted trees
5. Trend classification using a supervised ML model
6. Backtesting for time-series evaluation
7. Inference pipeline producing category forecasts and rankings

---

# Datasets Used

The project uses the **H&M Personalized Fashion Recommendations dataset**.

It contains three primary datasets.

## Transactions

Customer purchase history.

Contains approximately **31.7 million transactions**.

Fields include:

- purchase date
- article id
- customer id
- price
- sales channel

This dataset represents **actual retail demand**.

---

## Articles

Product metadata describing each item.

Examples of attributes:

- product type
- garment group
- department
- section
- color

This information allows products to be grouped into **product categories**.

---

## Customers

Customer demographic and behavioral information.

Examples:

- age
- club membership status
- newsletter activity

These signals help capture **consumer behavior patterns**.

---

# Modeling Strategy

Instead of forecasting demand at the individual product level, the system aggregates sales at the level of:

product_type_name × week

This produces stable time series suitable for forecasting.

Example:

| week | product_type_name | sales |
|-----|-----|-----|
| 2019-08-19 | Accessories set | 1 |
| 2019-08-26 | Accessories set | 2 |

After aggregation, the modeling dataset contains:

- ~130 product categories
- ~106 weeks of historical data
- ~13,780 observations

---

# Feature Engineering

The model incorporates multiple types of signals.

## Sales dynamics

Examples:

sales_lag_1  
sales_ma_4  
sales_std_8  
sales_momentum  

---

## Pricing signals

Examples:

avg_price  
avg_price_change  
price_ratio_to_ma4  

---

## Customer signals

Examples:

avg_buyer_age  
pct_active_buyers  
pct_fn_buyers  
pct_regular_news_buyers  

These features represent the type of customers purchasing each category.

---

## Calendar and seasonality

Examples:

week_of_year  
month  
quarter  
week_sin  
week_cos  

These help the model learn seasonal demand patterns.

---

# Models Used

The project uses **LightGBM (Gradient Boosted Decision Trees)** for both tasks.

## Demand Forecasting Model

Model:

LightGBM Regressor

Target:

target_sales_next_week

To stabilize variance, the model predicts:

log1p(sales)

Predictions are transformed back using:

expm1()

This improves performance for skewed demand distributions.

---

## Trend Detection Model

Model:

LightGBM Classifier

Categories:

rising  
stable  
falling  

The trend label is computed by comparing future demand to a moving average baseline.

---

# Evaluation Strategy

Three evaluation methods are used.

## Naive baseline

A naive forecast assumes:

next week sales = last week sales

This baseline provides a minimum performance threshold.

---

## Holdout time split

The dataset is split chronologically into:

train  
validation  
test  

This prevents information leakage from the future.

---

## Walk-forward backtesting

A rolling evaluation simulates real-world forecasting:

train → predict → move forward in time

Average backtest results:

MAE ≈ 541  
WAPE ≈ 0.245  

---

# Inference Pipeline

The inference pipeline generates predictions for the **next week** using the most recent data available.

Steps:

1. Load the latest modeling table
2. Select the most recent week for each category
3. Apply the demand forecasting model
4. Apply the trend classification model
5. Generate category rankings
6. Export results

---

# Project Structure

trendFashion/

│  
├── data/  
│   ├── raw  
│   ├── interim  
│   └── processed  

│  
├── models/  

│  
├── outputs/  

│  
├── src/  
│   ├── config  
│   ├── data  
│   ├── evaluation  
│   ├── features  
│   ├── modeling  
│   └── pipeline  

│  
├── main.py  
└── README.md  

---

# How to Use the Project

## Step 1 — Install dependencies

Install the required Python packages.

pip install pandas numpy scikit-learn lightgbm pyarrow

---

## Step 2 — Download dataset

Download the H&M dataset and place the files in:

data/raw/

Required files:

transactions_train.csv  
articles.csv  
customers.csv  

---

## Step 3 — Run the complete pipeline

Execute:

python main.py

This runs the entire workflow:

1. Data preprocessing
2. Weekly aggregation
3. Feature engineering
4. Model training
5. Model evaluation
6. Backtesting
7. Inference

---

## Step 4 — Run inference only (optional)

If models are already trained:

python -m src.pipeline.run_inference

---

# Output Files

Results are saved in:

outputs/

Main output:

forecast_next_week.csv

Contains predictions for all product categories.

Example columns:

| product_type_name | predicted_sales_next_week | predicted_trend_class |
|---|---|---|
| Trousers | 17112 | rising |
| Sweater | 14513 | rising |
| Dress | 6129 | rising |

---

Additional reports:

top_demand_categories.csv  
top_rising_categories.csv  
top_falling_categories.csv  
inference_summary.json  

---

# Example Forecast

Example output for the next predicted week:

| Category | Forecast Sales | Trend |
|---|---|---|
| Trousers | 17112 | rising |
| Sweater | 14513 | rising |
| Dress | 6129 | rising |
| Top | 5818 | rising |

---

# Key Capabilities

This system can:

- forecast weekly demand by fashion category
- detect emerging and declining trends
- rank categories by expected demand
- simulate realistic forecasting using time-series backtesting

---

# Future Improvements

Potential improvements include:

- incorporating promotion data
- adding weather signals
- integrating social media trend indicators
- forecasting at the product level
- multi-week forecasting horizons

---

# License

This project is intended for **educational and research purposes**.