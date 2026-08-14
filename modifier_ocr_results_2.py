import pandas as pd

# -----------------------------
# CONFIGURATION
# -----------------------------
INPUT_CSV = "/home/hp/Downloads/ocr_results_progress_15000.csv"       # <- change this
OUTPUT_CSV = "/home/hp/Downloads/ocr_results_progress_15000_modified_2.csv" # <- change thishis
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

# Filter by confidence
df_filtered = df[df["confidence"] >= CONF_THRESHOLD].copy()

# -----------------------------
# SORT AND GET TOP 2 AREAS
# -----------------------------
df_filtered = df_filtered.sort_values(["sample_id", "area"], ascending=[True, False])

# Get top 2 per sample
top2 = df_filtered.groupby("sample_id").head(2).copy()

# Assign rank (1 = largest, 2 = second largest)
top2["rank"] = top2.groupby("sample_id")["area"].rank(method="first", ascending=False)

# Pivot so both texts appear in the same row
pivoted = top2.pivot(index="sample_id", columns="rank", values=["text", "area", "confidence"])

# Flatten multi-index columns
pivoted.columns = [f"{col[0]}_{int(col[1])}" for col in pivoted.columns]
pivoted = pivoted.reset_index()

# Rename columns for clarity
pivoted.rename(columns={
    "text_1": "text_top1",
    "area_1": "area_top1",
    "confidence_1": "confidence_top1",
    "text_2": "text_top2",
    "area_2": "area_top2",
    "confidence_2": "confidence_top2",
}, inplace=True)

# -----------------------------
# SAVE TO CSV
# -----------------------------
pivoted.to_csv(OUTPUT_CSV, index=False)

print(f"✅ Done! Saved results with top-2 texts to:\n{OUTPUT_CSV}")
print(f"Total samples processed: {len(pivoted)}")
