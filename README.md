# Amazon Delivery Time Prediction

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://amizov.streamlit.app/)

A machine learning project and Streamlit web application that predicts delivery time (in minutes) using order details, agent metadata, location coordinates (Haversine distance), weather, traffic, area, vehicle, and product category.

## Project Structure

- `amazon_delivery.csv` — Raw dataset (43,739 rows; 43,648 rows after cleaning).
- `amazon_delivery.ipynb` — Exploratory notebook.
- `train.py` — End-to-end training script with a shared scikit-learn preprocessing `Pipeline` (`ColumnTransformer`), model comparison dictionary, and export to `best_model.pkl` and `model_metrics.json`.
- `best_model.pkl` — Saved best pipeline (preprocessing + trained regressor), loaded directly by the Streamlit app.
- `model_metrics.json` — Saved evaluation metrics from the latest training run.
- `app.py` — Streamlit application using the exact dataset category values and loading `best_model.pkl` locally.
- `requirements.txt` — Python dependencies.

## Preprocessing Pipeline

Both training and prediction use the same scikit-learn `Pipeline` saved inside `best_model.pkl`:

- **Numeric features** (`Agent_Age`, `Agent_Rating`, `Store_Latitude`, `Store_Longitude`, `Drop_Latitude`, `Drop_Longitude`, `Order_Month`, `Order_Day`, `Distance_km`):
  - `SimpleImputer(strategy="median")`
  - `StandardScaler()`
- **Categorical features** (`Vehicle`, `Weather`, `Traffic`, `Area`, `Category`):
  - `SimpleImputer(strategy="most_frequent")`
  - `OneHotEncoder(handle_unknown="ignore")`

### Dataset Categorical Values (used in `app.py`)

- **Vehicle:** `bicycle`, `motorcycle`, `scooter`, `van`
- **Weather:** `Sunny`, `Fog`, `Windy`, `Cloudy`, `Stormy`, `Sandstorms`
- **Traffic:** `Low`, `Medium`, `High`, `Jam`
- **Area:** `Urban`, `Semi-Urban`, `Metropolitian`, `Other`
- **Category:** `Apparel`, `Books`, `Clothing`, `Cosmetics`, `Electronics`, `Grocery`, `Home`, `Jewelry`, `Kitchen`, `Outdoors`, `Pet Supplies`, `Shoes`, `Skincare`, `Snacks`, `Sports`, `Toys`

## Model Comparison

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Ridge Regression | 26.3534 | 33.4183 | 0.5887 |
| Gradient Boosting | 17.7072 | 22.7517 | 0.8094 |
| **Random Forest (Best)** | **17.0567** | **22.1240** | **0.8197** |

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Train the model (creates/updates `best_model.pkl` and `model_metrics.json`):
   ```bash
   python train.py
   ```
3. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```
