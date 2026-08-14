import pandas as pd
import re

# Load dataset
df = pd.read_csv("/home/hp/Workspace/projects/68e8d1d70b66d_student_resource/student_resource/dataset/dataset_15000.csv")

# --- Extract value (float) ---
def extract_value(text):
    if pd.isna(text):
        return None
    match = re.search(r'\d+(?:\.\d+)?', str(text))
    if match:
        try:
            return float(match.group(0))
        except ValueError:
            return None
    return None

# --- Extract unit (e.g. 'Fl Oz', 'Ounce', etc.) ---
def extract_unit(text):
    if pd.isna(text):
        return None
    match = re.search(r'([a-zA-Z]+(?: [a-zA-Z]+)*)$', str(text).strip())
    return match.group(1) if match else None

# --- Extract number of packs from catalog_content ---
def extract_packs(text):
    if pd.isna(text):
        return None
    match = re.search(r'(?:Pack of|of|pack)\s*(\d+)', str(text), re.IGNORECASE)
    return int(match.group(1)) if match else None

# Apply extractions
df['value_numeric'] = df['value_unit'].apply(extract_value)
df['unit'] = df['value_unit'].apply(extract_unit)
df['number_of_packs'] = df['catalog_content'].apply(extract_packs)

# Save cleaned dataset
df.to_csv("/home/hp/Workspace/projects/68e8d1d70b66d_student_resource/student_resource/dataset/cleaned_dataset.csv", index=False)

print("✅ Cleaning completed and saved to cleaned_dataset.csv")
print(df.head())
