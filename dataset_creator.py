import pandas as pd
import re
import json

# --- Load both CSVs ---
llm_df = pd.read_csv("/home/hp/Workspace/projects/68e8d1d70b66d_student_resource/student_resource/dataset/llm_product_extraction_filtered.csv")       # has llm_output, sample_id, etc.
meta_df = pd.read_csv("/home/hp/Workspace/projects/68e8d1d70b66d_student_resource/student_resource/dataset/value_unit_with_packs.csv")        # has value_unit, number of packs, price, sample_id

# --- Function to safely extract JSON-like content ---
def parse_llm_output(text):
    try:
        # Try to find a valid JSON substring
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end != -1:
            json_text = text[start:end]
            data = json.loads(json_text)
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {"error": text}

# --- Extract structured data ---
llm_df["parsed"] = llm_df["llm_output"].apply(parse_llm_output)

# --- Extract brand, product, and flavor ---
def extract_field(parsed_text, field_name):
    if not isinstance(parsed_text, dict):
        return None
    text = parsed_text.get("error", "")
    pattern = rf"{field_name}\s*=\s*\"?([^\"]+)\"?"
    match = re.search(pattern, text, re.IGNORECASE)
    return match.group(1).strip() if match else None

llm_df["brand name"] = llm_df["parsed"].apply(lambda x: extract_field(x, "brand name"))
llm_df["product type"] = llm_df["parsed"].apply(lambda x: extract_field(x, "product type"))
llm_df["flavour"] = llm_df["parsed"].apply(lambda x: extract_field(x, "flavor"))

# --- Select only needed columns from LLM results ---
llm_selected = llm_df[["sample_id", "brand name", "product type", "flavour"]]

# --- Merge with metadata based on sample_id ---
merged = pd.merge(llm_selected, meta_df, on="sample_id", how="left")

# --- Reorder and rename columns ---
final_df = merged[["sample_id", "brand name", "product type", "flavour", "value_unit", "Number of packs", "price"]]

# --- Save to output CSV ---
final_df.to_csv("/home/hp/Workspace/projects/68e8d1d70b66d_student_resource/student_resource/dataset/dataset_15000.csv", index=False)

print("✅ Done! Saved to merged_product_data.csv")
