import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib

data = pd.read_csv("data/salary.csv")

print(data.head())
data["Age"]=data["Age"].fillna(data["Age"].mean())
data["Years of Experience"]=data["Years of Experience"].fillna(data["Years of Experience"].mean())
data["Salary"]=data["Salary"].fillna(data["Salary"].mean())
data["Gender"]=data["Gender"].fillna(data["Gender"].mode()[0])
data["Education Level"]=data["Education Level"].fillna(data["Education Level"].mode()[0])
data["Job Title"]=data["Job Title"].fillna(data["Job Title"].mode()[0])
print(data.isnull().sum())
data = data.drop_duplicates()
X=data[["Age","Years of Experience","Gender","Education Level","Job Title"]]
y=data["Salary"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
numerique=["Age","Years of Experience"]
categorical=["Gender","Education Level","Job Title"]
encoder=OneHotEncoder(handle_unknown="ignore")
prepa=ColumnTransformer([("cat",encoder,categorical)],remainder="passthrough")
model=LinearRegression()
pip=Pipeline([("prepa",prepa),("model",model)])
pip.fit(X_train,y_train)
pred=pip.predict(X_test)
r2=r2_score(y_test, pred)
mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
print("------------------------------------------------------------")
print("Linear Regression:")
print("R2 : ", r2)
print("MAE : ", mae)
print("RMSE : ", rmse)
print("------------------------------------------------------------")
print("Random Forest:")
model2=RandomForestRegressor(random_state=42,n_estimators=100)
pip2=Pipeline([("prepa",prepa),("model2",model2)])
pip2.fit(X_train,y_train)
pred2=pip2.predict(X_test)
r2=r2_score(y_test, pred2)
mae = mean_absolute_error(y_test, pred2)
rmse = np.sqrt(mean_squared_error(y_test, pred2))
print("R2 : ", r2)
print("MAE : ", mae)
print("RMSE : ", rmse)
print("------------------------------------------------------------")
print("Test avec GridSearchCV :")
param={"model2__n_estimators":[50,100,150]}
grid=GridSearchCV(pip2,param,cv=5,scoring="r2")
grid.fit(X_train,y_train)
print("Best param : " ,grid.best_params_)
print("Meilleur score CV :", grid.best_score_)
new_model=grid.best_estimator_
joblib.dump(new_model, "salary_model.pkl")
print("------------------------------------------------------------")

