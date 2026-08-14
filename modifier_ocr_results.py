import pandas as pd

# -----------------------------
# CONFIGURATION
# -----------------------------
INPUT_CSV = "/home/kavin/Downloads/ocr_results_progress_75000.csv"       # <- change this
OUTPUT_CSV = "/home/kavin/Downloads/ocr_results_progress_75000_modified.csv" # <- change this
CONF_THRESHOLD = 0.9

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv(INPUT_CSV) 

# Ensure correct dtypes
numeric_cols = ["x_min", "y_min", "x_max", "y_max", "confidence"]
df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

# Compute bounding box area
df["area"] = (df["x_max"] - df["x_min"]) * (df["y_max"] - df["y_min"])

# Filter out low-confidence boxes
df_filtered = df[df["confidence"] >= CONF_THRESHOLD]

# -----------------------------
# FIND MAX AREA PER SAMPLE
# -----------------------------
chosen_rows = (
    df_filtered.sort_values(["sample_id", "area"], ascending=[True, False])
    .groupby("sample_id", as_index=False)
    .first()[["sample_id", "text", "area", "confidence"]]
)

# Rename for clarity
chosen_rows.rename(columns={"text": "text_chosen"}, inplace=True)

# -----------------------------
# SAVE TO CSV
# -----------------------------
chosen_rows.to_csv(OUTPUT_CSV, index=False)

print(f"✅ Done! Saved filtered results to:\n{OUTPUT_CSV}")
print(f"Total samples selected: {len(chosen_rows)}")
