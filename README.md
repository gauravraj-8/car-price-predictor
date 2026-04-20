# 🚗 Car Price Prediction Project

A machine learning project that predicts the selling price of used cars using advanced feature engineering and CatBoost regression, deployed with a Streamlit web application.

---

## 🚀 Project Deliverables

* Trained regression model using **CatBoost**
* Advanced feature engineering pipeline
* Shared preprocessing for training and inference
* **Streamlit** web app for interactive predictions
* Saved model artifacts inside `model/`

---

## 📁 Project Structure

```text
car-price-project/
├── app.py
├── car_price_pipeline.py
├── train_model.py
├── README.md
├── data/
│   └── car_data.csv
├── model/
│   ├── model.pkl
│   └── metadata.json
└── project.ipynb
```

---

## 📊 Dataset

Source file: `data/car_data.csv`

* Rows: `4340`
* Columns: `9`
* Duplicate rows: `763`
* Target column: `Selling_Price`

### Features used:

* Brand
* Model
* Year
* KM_Driven
* Fuel
* Seller_Type
* Transmission
* Owner

---

## ⚙️ Preprocessing & Feature Engineering

Implemented in `car_price_pipeline.py`.

### 🧹 Data Cleaning

* Remove missing values
* Remove duplicate rows
* Remove outliers (top 5% of prices)

---

### 🧠 Engineered Features (KEY STRENGTH)

* `car_age = reference_year - Year`
* `km_per_year = KM_Driven / car_age`
* `age_km_interaction = car_age * KM_Driven`
* `age_squared = car_age²` ✅ *(non-linear feature for better modeling)*
* `brand_avg_price` (average price per brand)
* `is_first_owner` (binary ownership signal)

---

### 🏷️ Model Handling

* Top 20 models retained
* Remaining grouped as `"Other"`

---

### 🔢 Owner Encoding

* Test Drive Car → 0
* First Owner → 1
* Second Owner → 2
* Third Owner → 3
* Fourth & Above → 4

---

### 🔄 Encoding Strategy

* One-hot encoding applied to categorical variables

---

## 🤖 Model

Training script: `train_model.py`

### Algorithm Used:

* **CatBoost Regressor** (optimized for categorical-heavy data)

---

### 🧠 Why CatBoost?

* Handles categorical features efficiently
* Reduces need for heavy preprocessing
* Improves performance on structured data

---

### 🧪 Training Strategy

* Train-test split: 80% / 20%

* Log transformation applied to target:

  ```python
  y = log(Selling_Price)
  ```

* Early stopping + high iterations for optimal learning

---

## 📈 Final Model Performance

* **R² Score: 0.7008 🔥**
* **MAE: ₹95,629**

---

### 📊 Improvement Journey

| Stage    | R² Score   | MAE         |
| -------- | ---------- | ----------- |
| Baseline | 0.5861     | ₹151,388    |
| Improved | 0.6551     | ₹101,094    |
| Final    | **0.7008** | **₹95,629** |

---

## 💾 Saved Artifacts

* `model/model.pkl` → trained model
* `model/metadata.json` → features, metrics, supported inputs

---

## ▶️ How to Train

```bash
python train_model.py
```

---

## 🌐 Run the App

```bash
streamlit run app.py
```

Then open:

```
http://localhost:8501
```

---

## 💻 Streamlit Features

* User input form for car details
* Real-time price prediction
* Displays derived features:

  * `car_age`
  * `km_per_year`
* Shows model metrics (R², MAE)

---

## 🧠 Key Concepts Used

* Supervised Learning (Regression)
* Feature Engineering
* Log Transformation
* Outlier Handling
* Categorical Feature Handling
* Model Optimization (CatBoost)
* Model Deployment (Streamlit)

---

## ⚠️ Limitations

* No engine/mileage specs in dataset
* No car condition data
* Model relies on available structured features only

---

## 🚀 Future Improvements

* Add engine size & mileage datasets
* Try LightGBM / ensemble models
* Add price explainability (feature importance)
* Deploy app online (Streamlit Cloud)

---

## 🛠️ Tech Stack

* Python
* pandas
* scikit-learn
* CatBoost
* Streamlit
* NumPy
* pickle / JSON

---

## 💬 Summary

This project demonstrates a complete end-to-end machine learning pipeline for predicting used car prices, incorporating advanced feature engineering, optimized regression modeling, and an interactive web interface.

Achieved **R² > 0.70**, making it a strong ML project.
