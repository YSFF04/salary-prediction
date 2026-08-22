# Salary Prediction using Machine Learning

## Description

This project is a Machine Learning application designed to predict a person's salary based on several features such as age, gender, education level, job title, and years of experience.

The project compares different regression models and selects the best model using cross-validation and GridSearchCV.

## Dataset

The dataset contains the following variables:

* **Age** — Age of the person
* **Gender** — Gender
* **Education Level** — Education level
* **Job Title** — Professional position
* **Years of Experience** — Years of professional experience
* **Salary** — Target variable to predict

The dataset was cleaned before training. Missing values were handled and duplicate rows were removed.

## Technologies

* Python
* Pandas
* NumPy
* Scikit-learn
* Joblib

## Machine Learning Models

Two regression models were tested:

* Linear Regression
* Random Forest Regressor

The project also uses:

* `OneHotEncoder` for categorical variables
* `ColumnTransformer` for preprocessing
* `Pipeline` to combine preprocessing and the model
* `GridSearchCV` to find the best hyperparameters

## Results

After cleaning the dataset, the models achieved the following results:

| Model             |    R² |    MAE |   RMSE |
| ----------------- | ----: | -----: | -----: |
| Linear Regression | 0.849 | 14,237 | 19,371 |
| Random Forest     | 0.917 |  9,503 | 14,372 |

Random Forest achieved the best overall performance.

The best value found with GridSearchCV was:

```text
n_estimators = 100
```

## Prediction

The trained model is saved using Joblib and can be used later without retraining it.

The `predict.py` file loads the saved model and predicts the salary of a new person based on their information.

Example:

```text
Age: 25
Gender: Male
Education Level: Bachelor's
Job Title: Data Analyst
Years of Experience: 3
```

## Project Structure

```text
salary_prediction/
│
├── data/
│   └── salary.csv
│
├── train.py
├── predict.py
├── salary_model.pkl
└── README.md
```

## How to Run

First, activate the Python environment:

```bash
conda activate ml_salary
```

Train the model:

```bash
python train.py
```

Then use the trained model for prediction:

```bash
python predict.py
```

## Limitations

The quality of the predictions depends strongly on the quality of the dataset. Salary can also depend on factors that are not included in this dataset, such as company, location, industry, skills, and responsibilities.

Therefore, the model should be considered as an estimation tool rather than a system that predicts the exact salary of every individual.

## Author

**Youssef Yaakoubi**

Machine Learning / Artificial Intelligence Student
