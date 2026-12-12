# Simple Linear Regression Algorithm

A beginner-friendly Machine Learning project demonstrating **Simple Linear Regression** using Python and Scikit-learn.

This project explores the relationship between a person's weight and height using a real dataset. It covers the complete workflow, from data exploration and preprocessing to model training, prediction and evaluation.

## 📌 About the Project

Simple Linear Regression is a supervised Machine Learning algorithm used to predict a continuous numerical value based on a single independent variable.

In this project, we use a **Height-Weight Dataset** to understand how a person's weight is related to their height.

- **Independent Variable (X):** Weight
- **Dependent Variable (Y):** Height

The objective is to train a regression model that learns the relationship between weight and height and predicts height values for unseen data.

## 📂 Project Structure

```text
Simple-Linear-Regression-Algo/
│
├── Simple Linear Regression.ipynb
│
└── height-weight.csv
```

### Files Description

| File | Description |
|---|---|
| `Simple Linear Regression.ipynb` | Jupyter Notebook containing data exploration, preprocessing, model training, predictions and evaluation. |
| `height-weight.csv` | Dataset containing Weight and Height observations used to train and evaluate the regression model. |

## 🛠️ Technologies & Libraries Used

- **Python** – Programming language used for implementation.
- **Pandas** – Data loading and data manipulation.
- **NumPy** – Numerical computations.
- **Matplotlib** – Data visualization.
- **Seaborn** – Statistical data visualization.
- **Scikit-learn** – Data preprocessing, train-test splitting, Linear Regression and evaluation metrics.
- **Statsmodels** – Ordinary Least Squares (OLS) regression analysis.

## 📐 Mathematical Understanding

Simple Linear Regression represents the relationship between an independent variable and a dependent variable using a straight line.

The mathematical equation is:

\[
y = mx + c
\]

Where:

- **y:** Predicted output.
- **x:** Input feature.
- **m:** Slope of the regression line.
- **c:** Intercept.

In Machine Learning, the hypothesis function is represented as:

\[
h_\theta(x) = \theta_0 + \theta_1x
\]

Where:

- **θ₀:** Intercept.
- **θ₁:** Coefficient or slope.
- **hθ(x):** Predicted output.

The model learns the coefficient and intercept from training data to make predictions.

## ⚙️ Project Workflow

The notebook follows these steps:

### 1. Data Loading

Load the Height-Weight dataset using Pandas.

```python
df = pd.read_csv('height-weight.csv')
```

### 2. Exploratory Data Analysis (EDA)

Explore the dataset to understand the relationship between Weight and Height.

The notebook uses:

- `df.head()` to inspect the first few records.
- Scatter plots to visualize the relationship between Weight and Height.
- Correlation analysis to understand the relationship between the variables.
- Seaborn Pairplot for statistical visualization.

### 3. Feature Selection

Separate the independent and dependent variables.

```python
x = df[['Weight']]
y = df['Height']
```

- `x` contains the independent feature (Weight).
- `y` contains the dependent variable (Height).

### 4. Train-Test Split

Split the dataset into training and testing sets.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, Y_train, Y_test = train_test_split(
    x, y, test_size=0.25, random_state=42
)
```

- **75%** of the data is used for training.
- **25%** of the data is used for testing.
- `random_state=42` ensures reproducibility of the split.

### 5. Feature Standardization

Apply StandardScaler to standardize the Weight feature.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

The scaler learns the scaling parameters from the training data and applies the same transformation to the testing data.

### 6. Model Training

Import and initialize the Linear Regression model.

```python
from sklearn.linear_model import LinearRegression

regression = LinearRegression(n_jobs=-1)

regression.fit(X_train, Y_train)
```

The `fit()` method trains the model using the training data.

### 7. Model Parameters

Retrieve the learned coefficient and intercept.

```python
print("Coefficient or slope:", regression.coef_)
print("Intercept:", regression.intercept_)
```

- **Coefficient:** Represents the relationship between the standardized Weight feature and predicted Height.
- **Intercept:** Represents the model's predicted output when the standardized input is zero.

### 8. Prediction

Predict height values using the testing data.

```python
Y_pred = regression.predict(X_test)
```

The trained model uses unseen testing inputs to generate predictions.

### 9. Model Evaluation

Evaluate model performance using different regression metrics.

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error

mse = mean_squared_error(Y_test, Y_pred)
mae = mean_absolute_error(Y_test, Y_pred)
rmse = np.sqrt(mse)

print(mse)
print(mae)
print(rmse)
```

The notebook uses:

- **Mean Absolute Error (MAE):** Average absolute difference between actual and predicted values.
- **Mean Squared Error (MSE):** Average squared difference between actual and predicted values.
- **Root Mean Squared Error (RMSE):** Square root of MSE, expressed in the target variable's units.

### 10. R² Score

R², also known as the coefficient of determination, measures how well the regression model explains the variation in the target variable.

```python
from sklearn.metrics import r2_score

score = r2_score(Y_test, Y_pred)

print(score)
```

### 11. Adjusted R² Score

The notebook also calculates Adjusted R².

\[
Adjusted\ R^2 =
1-\frac{(1-R^2)(n-1)}{n-k-1}
\]

Where:

- **R²:** R-squared score.
- **n:** Number of observations.
- **k:** Number of independent variables.

Adjusted R² accounts for the number of independent variables in a regression model.

### 12. OLS Linear Regression

The notebook also explores Ordinary Least Squares (OLS) regression using Statsmodels.

```python
import statsmodels.api as sm

model = sm.OLS(Y_train, X_train).fit()

prediction = model.predict(X_test)

print(model.summary())
```

This provides a statistical summary of the regression model.

### 13. Prediction for New Data

Finally, use the trained model to predict the height for a new weight value.

```python
regression.predict(scaler.transform([[72]]))
```

The input is first standardized using the previously fitted scaler and then passed to the trained regression model.

## 📊 Dataset Information

The project uses `height-weight.csv`.

| Feature | Description |
|---|---|
| Weight | Independent variable (input feature) |
| Height | Dependent variable (target variable) |

- Total observations: **23**
- Total columns: **2**
- Problem type: **Supervised Learning**
- Machine Learning task: **Regression**

The notebook calculates a correlation of approximately **0.931** between Weight and Height in the complete dataset.

## 🚀 Getting Started

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/Arnavv029/Simple-Linear-Regression-Algo.git
```

### 2. Navigate to the Project Directory

```bash
cd Simple-Linear-Regression-Algo
```

### 3. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels jupyter
```

### 5. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the following notebook:

```text
Simple Linear Regression.ipynb
```

Run the notebook cells sequentially to explore the complete implementation.

## 🎯 Learning Outcomes

Through this project, you can understand:

- Fundamentals of Simple Linear Regression.
- Independent and dependent variables.
- Exploratory Data Analysis (EDA).
- Correlation between numerical variables.
- Train-test splitting.
- Feature standardization using StandardScaler.
- Difference between `fit_transform()` and `transform()`.
- Training a regression model using Scikit-learn.
- Understanding model coefficients and intercepts.
- Making predictions on unseen data.
- Regression evaluation metrics: MAE, MSE and RMSE.
- R² and Adjusted R².
- OLS regression using Statsmodels.

## 👨‍💻 Author

** Arnav Tiwari **

GitHub: [@Arnavv029] (https://github.com/Arnavv029)

---

If you find this project useful for understanding the fundamentals of Machine Learning, consider giving it a ⭐ on GitHub!
