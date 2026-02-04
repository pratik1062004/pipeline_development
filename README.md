# pipeline_development
# ==============================
# ETL PIPELINE AUTOMATION SCRIPT
# ==============================

# -------- IMPORT LIBRARIES --------
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split


# -------- EXTRACT PHASE --------
# Load dataset
data = pd.read_csv("customer.csv")
print("Extracted Data:")
print(data.head())


# -------- TRANSFORM PHASE --------
# Separate features and target
X = data.drop("Purchased", axis=1)
y = data["Purchased"]

# Define column types
numerical_cols = ["Age", "Salary"]
categorical_cols = ["City"]

# Numerical preprocessing pipeline
num_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing pipeline
cat_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(sparse=False))
])

# Combine pipelines
preprocessor = ColumnTransformer(
    transformers=[
        ("num", num_pipeline, numerical_cols),
        ("cat", cat_pipeline, categorical_cols)
    ]
)

# Full transformation pipeline
etl_pipeline = Pipeline(steps=[
    ("preprocessing", preprocessor)
])


# -------- LOAD PHASE --------
# Apply transformations
X_processed = etl_pipeline.fit_transform(X)

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y, test_size=0.2, random_state=42
)

print("\nETL Process Completed Successfully!")
print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)





