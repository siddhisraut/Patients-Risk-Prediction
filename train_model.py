
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.metrics import accuracy_score

# Load Dataset
df = pd.read_csv("patients_semi_supervised.csv")

# Select Features
X = df[[
    'Age',
    'BMI',
    'Glucose',
    'Blood_Pressure',
    'Cholesterol'
]].copy()

# Select Target
y = df['Risk'].astype(str).str.strip()

y = y.map({
    'Unknown': -1,
    'Low': 0,
    'High': 1
})

# Check Missing Values
if y.isnull().any():
    raise ValueError("Unknown values found in Risk column.")

y = y.astype(int)

# Separate Labeled and Unlabeled Data
labeled = y != -1
unlabeled = y == -1

X_labeled = X[labeled]
y_labeled = y[labeled]

# Split Labeled Data
X_train, X_test, y_train, y_test = train_test_split(
    X_labeled,
    y_labeled,
    test_size=0.2,
    random_state=42,
    stratify=y_labeled
)

# Add Unlabeled Data
X_unlabeled = X[unlabeled]

X_train = pd.concat([X_train, X_unlabeled])

y_train = pd.concat([
    y_train,
    pd.Series(-1, index=X_unlabeled.index, dtype=int)
])

# Standardization
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Base Model
base_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Self Training Model
model = SelfTrainingClassifier(
    base_model,
    threshold=0.75
)

# Train Model
model.fit(X_train_scaled, y_train)

# Prediction
y_pred = model.predict(X_test_scaled)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy * 100)

# Save Model and Scaler
with open("semi_supervised_model.pkl", "wb") as file:
    pickle.dump({
        "model": model,
        "scaler": scaler
    }, file)

print("Model Trained Successfully!")
print("Pickle File Saved Successfully!")
