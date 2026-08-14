import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ---------------------------
# STEP 1: LOAD AND CLEAN DATA
# ---------------------------
df = pd.read_csv("/home/hp/Workspace/projects/68e8d1d70b66d_student_resource/student_resource/dataset/dataset_15000.csv")

# Clean column names (remove spaces)
df.columns = df.columns.str.strip().str.replace(" ", "_")

# ---------------------------
# STEP 2: EXTRACT VALUE + UNIT
# ---------------------------
def extract_value(text):
    if pd.isna(text):
        return None
    match = re.search(r"(\d+(?:\.\d+)?)", str(text))
    return float(match.group(1)) if match else None

def extract_unit(text):
    if pd.isna(text):
        return None
    match = re.search(r"[a-zA-Z]+(?: [a-zA-Z]+)*$", str(text))
    return match.group(0).strip() if match else None

df["value_numeric"] = df["value_unit"].apply(extract_value)
df["unit"] = df["value_unit"].apply(extract_unit)

# Fill missing numeric fields
# Ensure 'Number_of_packs' is numeric

df["Number_of_packs"] = df["Number_of_packs"].fillna(1)
# Extract numeric part and coerce errors to NaN
df['value_unit_numeric'] = pd.to_numeric(df['value_unit'].str.extract(r'([\d\.]+)')[0], errors='coerce')

# Fill NaNs with mean or any strategy
df['value_unit_numeric'] = df['value_unit_numeric'].fillna(df['value_unit_numeric'].mean())
# y = y.fillna(y.mean())
df['Number_of_packs'] = df['Number_of_packs'].astype(str).str.extract(r'(\d+(?:\.\d+)?)')[0].astype(float)
df["value_numeric"] = df["value_numeric"].fillna(df["value_numeric"].median())

# Fill missing categorical fields
for col in ["brand_name", "product_type", "flavour", "unit"]:
    df[col] = df[col].fillna("Unknown")

# Fill missing prices (target) with mean or drop them
df['price'] = pd.to_numeric(df['price'], errors='coerce')
df['price'] = df['price'].fillna(df['price'].mean())

# # Then define X and y
# X = df[['brand name', 'product type', 'flavour', 'value_unit_numeric', 'number_of_packs']]
# y = df['price']


# ---------------------------
# STEP 3: FEATURE SELECTION
# ---------------------------
X = df[["brand_name", "product_type", "flavour", "unit", "value_numeric", "Number_of_packs"]]
y = df["price"]

# ---------------------------
# STEP 4: PREPROCESSING PIPELINE
# ---------------------------
categorical_features = ["brand_name", "product_type", "flavour", "unit"]
numeric_features = ["value_numeric", "Number_of_packs"]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
], remainder="passthrough")

# ---------------------------
# STEP 5: MODEL PIPELINE
# ---------------------------
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=200, random_state=42))
])

# ---------------------------
# STEP 6: TRAIN/TEST SPLIT
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------------------
# STEP 7: TRAIN MODEL
# ---------------------------
model.fit(X_train, y_train)

# ---------------------------
# STEP 8: EVALUATE
# ---------------------------
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"✅ Random Forest Model Trained Successfully!")
print(f"MAE: {mae:.3f}")
print(f"R² Score: {r2:.3f}")

# ---------------------------
# STEP 9: SAVE MODEL (optional)
# ---------------------------
import joblib
joblib.dump(model, "price_predictor_rf.pkl")

print("💾 Model saved as price_predictor_rf.pkl")
