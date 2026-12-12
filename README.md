
# 🚗 Used Car Price Prediction

A Machine Learning project that predicts the estimated selling price of a used car based on its specifications and condition.

This project uses Python, Pandas, NumPy, and Scikit-learn to train and evaluate different regression models. A Streamlit web application is also developed to test the trained model using custom or randomly generated car inputs.

---

## 📌 Project Overview

Buying and selling used cars can be difficult because vehicle prices depend on several factors, such as brand, model, mileage, engine performance, age, and accident history.

The objective of this project is to build a Machine Learning model that estimates used car prices based on these features.

The project also provides an interactive Streamlit dashboard where users can enter car details and receive an estimated price.

---

## ✨ Features

- 🚘 Used car price prediction.
- 🤖 Multiple Machine Learning regression models.
- 🎲 Random car input generator for model testing.
- ✍️ Manual input of car specifications.
- 🏷️ Dynamic brand and model selection.
- ⛽ Fuel type selection.
- ⚙️ Transmission selection.
- 📊 Prediction result visualization.
- 🔍 Encoded feature inspection.
- 💾 Trained model saved using Joblib.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Pandas | Data Processing |
| NumPy | Numerical Operations |
| Matplotlib | Data Visualization |
| Scikit-learn | Machine Learning |
| Streamlit | Frontend Development |
| Joblib | Model Saving and Loading |
| Jupyter Notebook | Model Development |

---

## 🧠 Machine Learning Models

The project explores the following regression algorithms:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient Boosting Regressor

The models are evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

The best-performing model is selected and saved for future predictions.

---

## 📊 Features Used for Prediction

The model uses the following input features:

| Feature | Description |
|---|---|
| Car Age | Age of the vehicle in years |
| Mileage | Total distance travelled |
| Horsepower | Engine horsepower |
| Engine Size | Engine capacity in litres |
| Accident Flag | Whether the car has accident history |
| Clean Title Flag | Whether the car has a clean title |
| Brand | Manufacturer of the car |
| Model | Specific car model |
| Fuel Type | Type of fuel used |
| Transmission | Transmission type |

---

## 📁 Project Structure

```text
Used_Car_Price_Prediction/
│
├── app.py
│
├── Used_Car_Price_Prediction.ipynb
│
├── used_cars.csv
│
├── used_car_price_model.pkl
│
├── used_car_features.pkl
│
├── requirements.txt
│
└── README.md
```

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/amitpatidar123/Used_Car_Price_Prediction.git
```

### 2. Navigate to Project Directory

```bash
cd used_car_price_prediction
```

### 3. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Application

Make sure the following files are present:

- app.py
- used_cars.csv
- used_car_price_model.pkl
- used_car_features.pkl

Run the following command:

```bash
streamlit run app.py
```

The application will open in your browser.

Default local URL:

```text
http://localhost:8501
```

---

## 🎯 How to Use the Application

1. Open the Streamlit application.
2. Select a car brand.
3. Select a model from the dynamically filtered model list.
4. Enter the car specifications.
5. Select fuel type and transmission.
6. Provide accident history and clean title information.
7. Click **Predict Car Price**.
8. View the estimated car price.

### Random Input Testing

You can also click the **Generate Random Car** button in the sidebar.

The application automatically generates random car specifications so you can test your trained Machine Learning model with different inputs.

---

## 💾 Model Saving

The trained model and feature names are saved using Joblib.

```python
import joblib

joblib.dump(best_model, "used_car_price_model.pkl")

joblib.dump(
    X.columns.tolist(),
    "used_car_features.pkl"
)
```

The Streamlit application loads these files to generate predictions without retraining the model.

---

## 📈 Evaluation Metrics

The models are evaluated using three performance metrics:

- **MAE:** Measures the average absolute prediction error.
- **RMSE:** Measures prediction error while penalizing larger errors.
- **R² Score:** Measures how well the model explains variations in car prices.

---

## 🔮 Future Improvements

- Integrate real-time used car market prices.
- Improve prediction accuracy with additional features.
- Add car image upload functionality.
- Deploy the application online.
- Add interactive price comparison charts.
- Support multiple currencies.
- Build a larger dataset for better model generalization.

---

## 👨‍💻 Author

**Amit Patidar**

Machine Learning Project

---

## 📜 License

This project is developed for educational and learning purposes.
