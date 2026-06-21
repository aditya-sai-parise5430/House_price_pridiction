# House Price Prediction

##  Project Overview
This project is a comprehensive machine learning regression analysis aimed at predicting house prices based on various property features such as total area, number of rooms, location, and age. The goal is to replace guesswork with a data-driven model that can accurately estimate the fair market value of real estate properties and identify the most influential factors driving those prices.

This project was completed as part of a professional internship program to demonstrate end-to-end data science and software development skills.

---

##  Technology Stack
*   **Language:** Python 3.x
*   **Environment:** Jupyter Notebook
*   **Data Manipulation:** Pandas, NumPy
*   **Machine Learning:** Scikit-Learn
*   **Data Visualization:** Matplotlib, Seaborn
*   **Reporting:** FPDF / Matplotlib

---

##  Dataset Information
The dataset used is the **Housing Prices Dataset** sourced from Kaggle.
*   **Total Samples:** 545
*   **Features:** 13 variables (including Target)
*   **Target Variable:** `price`
*   **Key Predictors:** `area`, `bedrooms`, `bathrooms`, `stories`, `mainroad`, `guestroom`, `basement`, `airconditioning`, `parking`, `prefarea`, `furnishingstatus`

---

##  Software Development Process & Methodology

The project was executed following standard data science and software engineering life cycle steps:

### 1. Data Loading & Exploration
*   Loaded the raw CSV file using Pandas.
*   Performed initial exploratory data analysis (EDA) to understand the shape, data types, and structural integrity of the dataset.
*   Identified target features and independent variables.
*   Conducted missing value analysis to determine data completeness.

### 2. Data Cleaning & Preprocessing
*   Filtered out any incomplete or missing data points.
*   Removed duplicated records to prevent model bias.
*   **Feature Engineering:** Converted categorical text columns (e.g., yes/no flags, furnishing status) into machine-readable numeric formats using One-Hot Encoding (`pd.get_dummies()`).

### 3. Model Building & Training
*   Divided the dataset into Training (80%) and Testing (20%) sets using a fixed random state for reproducibility.
*   **Baseline Model:** Implemented a standard `LinearRegression` model.
*   **Advanced Model:** Implemented a `RandomForestRegressor` to capture non-linear, complex relationships between features.
*   Evaluated model performance using industry-standard metrics:
    *   Mean Absolute Error (MAE)
    *   Root Mean Squared Error (RMSE)
    *   R-Squared ($R^2$) Score

### 4. Data Visualization
Created an automated pipeline to generate visual artifacts representing our findings:
*   **Histogram:** Showing the probability distribution of property prices.
*   **Correlation Heatmap:** To statistically identify which features most strongly impact the target price.
*   **Scatter Plot:** Comparing the Actual Prices against the Predicted Prices to visually validate the Random Forest model's accuracy.

### 5. Insights & Reporting
*   Extracted actionable business insights from the model coefficients and correlation heatmaps.
*   Generated an automated, final 1-page PDF summary detailing the accuracy, surprising data correlations, and recommendations for real estate agencies.

---

##  How to Run Locally

1. Clone this repository:
   ```bash
   git clone https://github.com/aditya-sai-parise5430/House_price_pridiction.git
   cd House_price_pridiction
   ```

2. Install required dependencies:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn jupyter
   ```

3. Start the Jupyter Notebook server:
   ```bash
   jupyter notebook
   ```

4. Open `HousePricePrediction_AdityaSai/analysis.ipynb` in your browser and run all cells.

---

##  Key Findings
*   **Top Predictors:** Physical property area, the number of bathrooms, and the number of stories have the highest positive correlation with the final selling price.
*   **Model Accuracy:** The Random Forest model successfully predicted house prices with high accuracy, notably outperforming the standard linear regression baseline by understanding complex feature intersections.
*   **Recommendation:** Investors and real estate agencies should prioritize properties with large physical footprints and multiple bathrooms, as these historically yield the highest market valuation.

---
##  Author
* **Aditya Sai Parise**
* [LinkedIn](https://www.linkedin.com/) | [GitHub](https://github.com/aditya-sai-parise5430) | [Portfolio](#)

