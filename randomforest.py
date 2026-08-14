import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# --- Load your data ---
df = pd.read_csv("/home/hp/Workspace/projects/68e8d1d70b66d_student_resource/student_resource/dataset/dataset_15000.csv")

# --- Split 'value_unit' into numeric and unit ---
df[['value', 'unit']] = df['value_unit'].str.extract(r'([\d\.]+)\s*(\w+)', expand=True)

# 🧹 Clean up invalid or missing numeric entries
df['value'] = (
    df['value']
    .replace('.', '')      # remove stray dots
    .replace('', None)     # empty string to None
    .astype(str)           # make sure everything is a string
)
df['value'] = pd.to_numeric(df['value'], errors='coerce')  # invalids → NaN

# Optionally fill NaN with median or 0
df['value'] = df['value'].fillna(df['value'].median())

# --- Define features and target ---
X = df[['brand name', 'product type', 'flavour', 'unit', 'value', 'Number of packs']]
y = df['price']

# --- Split data ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Define preprocessing ---
categorical_features = ['brand name', 'product type', 'flavour', 'unit']
numeric_features = ['value', 'Number of packs']

preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
    ('num', StandardScaler(), numeric_features)
])

# --- Define model ---
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=300, random_state=42))
])

# --- Train ---
model.fit(X_train, y_train)

# --- Evaluate ---
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)

print(f"✅ MAE: {mae:.2f}")
