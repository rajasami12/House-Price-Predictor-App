# 🏠 House Price Predictor for Pakistan

A beginner-friendly machine learning project that estimates house prices in Pakistan. Choose a city and area, enter the size, bedrooms and bathrooms, and the app gives an instant price estimate based on real [Zameen.com](https://www.zameen.com) listings.

**🔗 Live demo:** https://house-price-predictor-app-rcxr4gysep9rapd8hbcjqi.streamlit.app/

> AI Lab course project, Department of Software Engineering, Federal Urdu University of Arts, Science and Technology (FUUAST), Islamabad.

---

## ❓ The problem

Property prices in Pakistan change from city to city and even from one neighbourhood to another. Most families depend on agents or word of mouth, so buyers can easily overpay. This project gives a quick, data-based reference price.

## ✨ Features

- **📊 Dashboard:** average price by city, price distribution, size vs price, and the most expensive areas
- **💰 Price Estimator:** pick city and area, enter size in Marla, Kanal or sq ft, and get an estimate with a typical range and a check against similar real listings
- **🔍 Search Areas:** search any area or city, compare listings and prices, and jump to the estimator
- **🧪 Testing & Accuracy:** model accuracy, actual vs predicted chart, a spot check on real houses, and 10 built-in automated tests
- Input validation, so wrong values like an area of 0 are rejected with a clear message

## 📦 Dataset

- Source: **Zameen.com Property Data** on Kaggle
- After cleaning: **69,094 houses for sale** from **5 cities** (Lahore, Karachi, Islamabad, Rawalpindi, Faisalabad) and **303 named areas**
- Cleaning steps: kept houses for sale, converted sizes to square feet (1 Marla = 272.25 sq ft, 1 Kanal = 5445 sq ft), removed the cheapest and most expensive 1% of prices and sizes, removed listings with 0 or more than 10 bedrooms or bathrooms, and removed cities with fewer than 100 listings
- File in this repo: `zameen_app_data.csv`

## 🤖 How the model works

1. Inputs: city, area, size (sq ft), bedrooms, bathrooms
2. City and area are converted to numbers with one-hot encoding
3. A **Linear Regression** model (scikit-learn) learns from 80% of the houses
4. It is tested on the other 20%, which it has never seen

| Model | R² score | Average error (MAE) |
|---|---|---|
| City, size, bedrooms, bathrooms | 0.68 | about Rs 9.6 million |
| **+ Area (used in the app)** | **0.83** | **about Rs 6.1 million** |

The model is trained when the app starts, so no separate model file is needed.

## 🚀 Run it on your computer

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO-NAME.git
cd YOUR-REPO-NAME
pip install -r requirements.txt
streamlit run app.py
```

## 📁 Project files

| File | What it does |
|---|---|
| `app.py` | The Streamlit app (dashboard, estimator, search, testing) |
| `zameen_app_data.csv` | The cleaned dataset used for training and charts |
| `requirements.txt` | Python libraries needed |

## ⚠️ Limitations

- Only cities in the dataset are supported. **Quetta and Multan have no listings in it**, so they are not available yet.
- Prices are **asking prices** from listings, which can be higher than the final sale price.
- The model does not know the age, condition, street or exact plot of a house.
- A straight-line model tends to under-predict very expensive houses.
- The estimate is a guide, not an official valuation.

## 🔮 Future work

- Add more cities such as Quetta and Multan when data is available
- Try other models like Random Forest and compare them
- Add house age, condition and nearby facilities as inputs

## 👥 Team

- Muhammad Hafeez (Group Leader)
- Mauvia Zia
- Muhammad Sami Ur Rehman
- Muhammad Saif Ur Rehman

**Course:** AI Lab  |  **Submitted to:** Ms. Fatima Noor

## 🙏 Credits

Data from Zameen.com via Kaggle, used here for educational purposes. Built with Python, pandas, scikit-learn, Altair and Streamlit.
