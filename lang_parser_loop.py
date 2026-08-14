from transformers import pipeline
from huggingface_hub import login
import pandas as pd
import json
import re
from tqdm import tqdm

# --- Authenticate (your token ideally should be from env variable) ---
login("")

# --- Load model ---
pipe = pipeline(
    "text2text-generation",
    model="google/flan-t5-large",  # ~3B params, good quality and efficient
    device_map="auto"
)

# --- Helper to clean and extract item name from catalog_content ---
def extract_item_name(catalog_content: str) -> str:
    """
    Extracts the 'Item Name' portion from the 'catalog_content' text.
    """
    if not isinstance(catalog_content, str):
        return ""
    match = re.search(r"Item Name:\s*(.*?)\s*(?:Value:|Bullet Point|Product Description|$)", catalog_content, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return catalog_content.strip()

# --- LLM-based extractor ---
def llm_extract_product_details(text):
    prompt = f"""
Extract the following product attributes from this item description: 
- brand name 
- product type 
- flavor or variant 
- pack count 
- weight or volume 
generate the output in JSON format.
The brand name is contained in the first words of the input.
The brand name may contain multiple words and is usually a proper noun like "Salerno".
The brand name might also have special characters like apostrophes.
The brand name is usually a word that you would find in a dictionary of company names or a word which is not known to you. 
In case you encounter a word that is not known by you, classify it as the brand name. 
If any attribute is missing, use null. 
Usually the product type is a common grocery item like cookies, herbs, sauce, soup, snack, cereal, chips, candy, juice, drink, bowl, pasta, powder, mix, bar, cracker, seasoning, cooking wine, etc. 
The product type does not contain numbers. 
The product type does not contain an apostrophe. 
The flavor is often an adjective like original, creamy, spicy, mild, green, chocolate, etc. 
The pack count is given as "pack of N" or "N pack". If the word "pack" is not there, change output for "pack count" as "1". 
The pack count does not have any units like oz, ounce, ounces, fl, lb, g or kg. 
The weight is usually given in oz, ounce, ounces, fl, lb, g, kg. 
Product: "{text}"
"""

    response = pipe(
        prompt,
        max_new_tokens=512,
        temperature=0.0,
        do_sample=False
    )[0]['generated_text']
    print(response)

    # Extract JSON portion
    start = response.find("{")
    end = response.rfind("}") + 1
    if start != -1 and end != -1:
        response = response[start:end]
    else:
        response = '{"brand_name": null, "product_type": null, "flavor_or_variant": null, "pack_count": null, "weight_or_volume": null}'

    # Safe JSON parse
    try:
        data = json.loads(response)
    except json.JSONDecodeError:
        data = {
            "brand_name": None,
            "product_type": None,
            "flavor_or_variant": None,
            "pack_count": None,
            "weight_or_volume": None,
        }

    return data


# --- Load CSV ---
csv_path = "/home/hp/Workspace/projects/68e8d1d70b66d_student_resource/student_resource/dataset/train.csv"
df = pd.read_csv(csv_path)

# --- Process the first 100 items ---
results = []
for idx, row in tqdm(df.head(100).iterrows(), total=100, desc="Processing items"):
    catalog_content = str(row["catalog_content"])
    item_name = extract_item_name(catalog_content)
    details = llm_extract_product_details(item_name)
    details["extracted_item_name"] = item_name  # for reference
    results.append(details)

# --- Merge LLM results with original CSV ---
parsed_df = pd.DataFrame(results)
output_df = pd.concat([df.head(100).reset_index(drop=True), parsed_df], axis=1)

# --- Save output ---
output_path = "/home/hp/Workspace/projects/68e8d1d70b66d_student_resource/student_resource/dataset/products_parsed.csv"
output_df.to_csv(output_path, index=False)

print(f"\n✅ Extraction complete. Results saved to:\n{output_path}")
