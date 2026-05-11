import warnings
warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
import pickle
import json
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv('Salary_Data.csv')
df = df.dropna()

le_gender = LabelEncoder()
le_edu = LabelEncoder()
le_job = LabelEncoder()

df['Gender'] = le_gender.fit_transform(df['Gender'])
df['Education Level'] = le_edu.fit_transform(df['Education Level'])
df['Job Title'] = le_job.fit_transform(df['Job Title'])

X = df[['Age', 'Gender', 'Education Level', 'Job Title', 'Years of Experience']]
y = df['Salary']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"MSE: {mse:.2f}")
print(f"R2 Score: {r2:.4f}")

pickle.dump(model, open('salary_model.pkl', 'wb'))
pickle.dump(le_gender, open('le_gender.pkl', 'wb'))
pickle.dump(le_edu, open('le_edu.pkl', 'wb'))
pickle.dump(le_job, open('le_job.pkl', 'wb'))

meta = {
    'gender_classes': le_gender.classes_.tolist(),
    'edu_classes': le_edu.classes_.tolist(),
    'job_classes': le_job.classes_.tolist(),
    'mse': mse,
    'r2': r2
}
json.dump(meta, open('model_meta.json', 'w'))
print("Model saved successfully!")
