import pandas as pd
import numpy as np

df=pd.read_csv('info.csv')

print("----first rows----")
print(df.head())

print("----last rows----")
print(df.tail())

print("----rows and columns----")
print(df.shape)

print("----data types----")
print(df.info())

print("----statistical info----")
print(df.describe())

print("----null values----")
print(df.isnull().sum())


print("----REMOVING DUPLICATES----")

print("----duplicated value----")
print(df.duplicated().sum())

print("----duplicates in same dataset----")
print(df.duplicated(subset=[
    'Age','Gender','Department','Salary','Education','Experience'
]).sum())

df=df.drop_duplicates(subset=[
    'Age','Gender','Department','Salary','Education','Experience'
], keep='first')

print("----removing duplicates----")
print(df)



print("---- HANDLING MISSING VALUES----")

df['Experience']=df['Experience'].fillna(df['Experience'].mean())

df['Salary']=df['Salary'].fillna(df['Salary'].mean())

df['Gender']=df['Gender'].fillna(df['Gender'].mode()[0])

print(df)

print("----null values----")
print(df.isnull().sum())



print("---- HANDLING OUTLIERS ----")

numerical_columns = ['Age', 'Experience', 'Salary']

for col in numerical_columns:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - (1.5 * IQR)
    upper_bound = Q3 + (1.5 * IQR)

    print("\nColumn:", col)
    print("Q1:", Q1)
    print("Q3:", Q3)
    print("IQR:", IQR)
    print("Lower Bound:", lower_bound)
    print("Upper Bound:", upper_bound)


for col in numerical_columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - (1.5 * IQR)
    upper_bound = Q3 + (1.5 * IQR)

    df[col] = df[col].clip(
        lower=lower_bound,
        upper=upper_bound
    )

print("Dataset after outlier capping:")
print(df)



print("----HANDLING INCONSISTENT DATA----")

print("---- BEFORE CLEANING ----")
print(df)

# Handling Gender inconsistencies
df["Gender"] = df["Gender"].str.strip().str.lower()

df["Gender"] = df["Gender"].replace({
    "m": "Male",
    "male": "Male",
    "f": "Female",
    "female": "Female"
})

# Handling Education inconsistencies
df["Education"] = df["Education"].str.strip().str.lower()

df["Education"] = df["Education"].replace({
    "b.tech": "BTech",
    "btech": "BTech",
    "mba": "MBA",
    "mtech": "MTech",
    "bca": "BCA"
})

# Handling Department inconsistencies
df["Department"] = df["Department"].str.strip().str.lower()
print
df["Department"] = df["Department"].replace({
    "it": "IT",
    "information technology": "IT",
    "hr": "HR",
    "human resource": "HR",
    "finance": "Finance"
})

print("\n---- AFTER CLEANING ----")
print(df)

# Save cleaned data
df.to_csv("employee_cleaned.csv", index=False)


print("----NORMALIZATION----")

("Before Normalization")
print(df[numerical_columns].head())

for col in numerical_columns:
    min_value = df[col].min()
    max_value = df[col].max()

    df[col] = (df[col] - min_value) / (max_value - min_value)

print("After Normalization")
print(df[numerical_columns].head())



import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("info.csv")

print("---- EMPLOYEE DATASET ----")
print(df)

# Convert columns into numeric values
df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
df['Experience'] = pd.to_numeric(df['Experience'], errors='coerce')
df['Salary'] = pd.to_numeric(df['Salary'], errors='coerce')

# Handle missing values
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Experience'] = df['Experience'].fillna(df['Experience'].median())

# Remove rows with missing Salary
df = df.dropna(subset=['Salary'])

# Input and output
X = df[['Age', 'Experience']]
y = df['Salary']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Model evaluation
print("\n---- MODEL EVALUATION ----")

print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Display coefficients
print("\nIntercept:", model.intercept_)
print("Age Coefficient:", model.coef_[0])
print("Experience Coefficient:", model.coef_[1])

# New employee prediction
new_employee = pd.DataFrame({
    'Age': [30],
    'Experience': [5]
})

predicted_salary = model.predict(new_employee)

print("\n---- SALARY PREDICTION ----")
print("Age: 30")
print("Experience: 5 years")
print("Predicted Salary:", round(predicted_salary[0], 2))
