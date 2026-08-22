import pandas as pd
import joblib

model = joblib.load("salary_model.pkl")

personne = pd.DataFrame([{
    "Age": 25,
    "Gender": "Male",
    "Education Level": "Master's",
    "Job Title": "Data Analyst",
    "Years of Experience": 10
}])

prediction = model.predict(personne)

print("Salaire prédit :", prediction[0])