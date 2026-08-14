import pandas as pd
import re

# Load your dataset
df = pd.read_csv("/home/hp/Workspace/projects/68e8d1d70b66d_student_resource/student_resource/dataset/train.csv")

# --- Regex patterns ---
value_unit_pattern = r"Value:\s*([0-9.]+)\s*Unit:\s*([A-Za-z]+(?:\s*[A-Za-z]+)?)"
pack_pattern = r"(?:[Pp]ack\s*of\s*([0-9]+)|([0-9]+)\s*[Pp]ack)"

def extract_value_unit(text):
    match = re.search(value_unit_pattern, str(text))
    if match:
        value = match.group(1).strip()
        unit = match.group(2).strip()
        return f"{value} {unit}"
    return None

def extract_pack_count(text):
    match = re.search(pack_pattern, str(text))
    if match:
        # Either group 1 (Pack of N) or group 2 (N Pack)
        return match.group(1) or match.group(2)
    return None

# --- Apply extraction functions ---
df["value_unit"] = df["catalog_content"].apply(extract_value_unit)
df["Number of packs"] = df["catalog_content"].apply(extract_pack_count)

# --- Keep relevant columns ---
result = df[["sample_id", "price", "value_unit", "Number of packs"]]

# --- Save to CSV ---
result.to_csv("/home/hp/Workspace/projects/68e8d1d70b66d_student_resource/student_resource/dataset/value_unit_with_packs.csv", index=False)

print("✅ Extraction complete. Saved to value_unit_with_packs.csv")

