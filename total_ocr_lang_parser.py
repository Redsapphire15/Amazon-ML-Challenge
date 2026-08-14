import pandas as pd
from transformers import pipeline
from huggingface_hub import login
import json
from pathlib import Path

# -----------------------------
# CONFIGURATION
# -----------------------------
LLM_MODEL = "google/flan-t5-large"
HF_TOKEN = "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"  # your token

# Paths
FILTERED_RESULTS_CSV = Path("/home/kavin/Downloads/ocr_results_progress_75000_modified.csv")  # columns: sample_id, text_chosen, area, confidence
FULL_DATASET_CSV = Path("/home/kavin/Downloads/amazon_ws/dataset/train.csv")          # columns: sample_id, catalog_content, image_link, price
OUTPUT_CSV = Path("/home/kavin/Downloads/amazon_ws/dataset/llm_product_extraction_filtered_last30k.csv")

# -----------------------------
# LOGIN + LOAD MODEL
# -----------------------------
login(HF_TOKEN)

pipe = pipeline(
    "text2text-generation",
    model=LLM_MODEL,
    device_map="auto"
)

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------
def extract_item_name(catalog_text):
    """Extract only the 'Item Name' part from catalog_content."""
    if isinstance(catalog_text, str) and "Item Name:" in catalog_text:
        part = catalog_text.split("Item Name:")[1]
        if "\\nBullet" in part:
            part = part.split("\\nBullet")[0]
        elif "Bullet Point" in part:
            part = part.split("Bullet Point")[0]
        return part.strip()
    return ""

def llm_extract_product_details(text, brand_pred):
    """Run the LLM with your fixed prompt."""
    prompt = f"""
Extract the following product attributes from this item description: 
- brand name 
- product type 
- flavor
- pack count 
- weight or volume 
Generate the output in JSON format always and do not ever give the input fully as the output without any attributes.
You can drop some parts of the input in order to fulfill the rules given.
The brand name is contained in the first words of the input.
The brand name may contain multiple words and is usually a proper noun like "Salerno".
The brand name might also have special characters like apostrophes.
The brand name is usually a word that you would find in a dictionary of company names. 
"{brand_pred}" might be present in the brand name or product type possibly with some spelling error.
 
If any attribute is missing, use null. 
Usually the product type is a common grocery item like cookies, herbs, sauce, virgin oil, soup, snack, cereal, chips, candy, juice, drink, bowl, pasta, powder, mix, bar, cracker, seasoning, cooking wine, etc. 

The product type does not contain numbers. 
The product type does not contain an apostrophe. 
The flavor is often an adjective like original, creamy, spicy, mild, green, olive, chocolate, etc. 
The flavor never contains any numbers or the word "Pack" or units like oz, ounce, ounces, fl, lb, g or kg.
The pack count is given as "pack of N" or "N pack". If the word "pack" is not there, change output for "pack count" as "1". 
The pack count does not have any units like oz, ounce, ounces, fl, lb, g or kg. 
The weight is usually given in oz, ounce, ounces, fl oz, lb, g, kg. 
Product: "{text}"
"""
    response = pipe(
        prompt,
        max_new_tokens=512,
        temperature=0.0,
        do_sample=False
    )[0]['generated_text']

    # Extract JSON portion
    start, end = response.find("{"), response.rfind("}") + 1
    if start != -1 and end != -1:
        response = response[start:end]
    try:
        data = json.loads(response)
    except json.JSONDecodeError:
        data = {"error": response}
    return data


# -----------------------------
# LOAD DATASETS
# -----------------------------
filtered_df = pd.read_csv(FILTERED_RESULTS_CSV)
full_df = pd.read_csv(FULL_DATASET_CSV)

# Restrict to sample_ids in filtered results
full_df = full_df[full_df["sample_id"].isin(filtered_df["sample_id"])].copy()

# Extract Item Name
full_df["item_name"] = full_df["catalog_content"].apply(extract_item_name)

# Merge on sample_id (only those in filtered_df)
merged = pd.merge(
    filtered_df[["sample_id", "text_chosen", "area", "confidence"]],
    full_df[["sample_id", "item_name"]],
    on="sample_id",
    how="inner"
)

print(f"📄 Running LLM extraction for {len(merged)} items (based on filtered results)")

# -----------------------------
# RUN LLM EXTRACTION
# -----------------------------
results = []

for i, row in merged.iterrows():
    sample_id = row["sample_id"]
    text = row["item_name"]
    brand_pred = row["text_chosen"]

    print(f"\n🔹 Processing {i+1}/{len(merged)} | ID: {sample_id}")
    if not isinstance(text, str) or len(text.strip()) == 0:
        results.append({
            "sample_id": sample_id,
            "brand_pred": brand_pred,
            "input_text": text,
            "llm_output": json.dumps({"error": "Missing item name"})
        })
        continue

    data = llm_extract_product_details(text, brand_pred)
    results.append({
        "sample_id": sample_id,
        "brand_pred": brand_pred,
        "input_text": text,
        "llm_output": json.dumps(data)
    })
    # if x==10:
    #     break

# -----------------------------
# SAVE RESULTS
# -----------------------------
out_df = pd.DataFrame(results)
out_df.to_csv(OUTPUT_CSV, index=False)
print(f"\n✅ LLM extraction complete!")
print(f"💾 Results saved to: {OUTPUT_CSV}")
