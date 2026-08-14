import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import xgboost as xgb
import scipy.sparse as sp


# --- Load Dataset ---
df = pd.read_csv("/home/kavin/Downloads/68e8d1d70b66d_student_resource/student_resource/dataset/train.csv")  # columns: sample_id, catalog_content, image_link, price


# --- Text Cleaning Function ---
def clean_text(text):
    if pd.isna(text):
        return ""
    text = re.sub(r'\s+', ' ', text)           # collapse whitespace
    text = re.sub(r'[^A-Za-z0-9\s]', '', text) # remove special chars
    text = text.strip()
    return text


df['text'] = df['catalog_content'].apply(clean_text)
print(df['text'])

# --- Product Detail Parser ---
def parse_product_details(text):
    """
    Extract structured product info from text using regex + heuristics.
    """
    # Defensive check
    if not isinstance(text, str):
        return {"brand": None, "product_type": None, "flavor": None, "pack_count": None, "weight": None}

    # --- Brand ---
    brand_match = re.search(r"^([A-Z][a-z]+(?:\s[A-Z][a-z]+)*)", text)
    brand = brand_match.group(1) if brand_match else None

    # --- Product type ---
    product_match = re.search(r"(Cookies|Sauce|Soup|Snack|Cereal|Chips|Candy|Juice|Drink|Bowl|Pasta|Mix|Bar|Cracker|Cooking Wine)", text, re.IGNORECASE)
    product_type = product_match.group(1).title() if product_match else None

    # --- Flavor / Variant ---
    flavor_match = re.search(r"\b(Green|Mild|Spicy|Original|Creamy|Chocolate|Vanilla|Chicken|Butter)\b", text, re.IGNORECASE)
    flavor = flavor_match.group(1).title() if flavor_match else None

    # --- Pack count ---
    pack_match = re.search(r"[Pp]ack of (\d+)", text)
    pack_count = int(pack_match.group(1)) if pack_match else None

    # --- Weight / Volume ---
    weight_match = re.search(r"(\d+(\.\d+)?)\s?(Ounce|Oz|Fl Oz|Pound|Lb|Gram|G|Kg)", text, re.IGNORECASE)
    weight = None
    if weight_match:
        weight = f"{weight_match.group(1)} {weight_match.group(3)}"

    return {
        "brand": brand,
        "product_type": product_type,
        "flavor": flavor,
        "pack_count": pack_count,
        "weight": weight
    }


# --- Apply Parser to Each Row ---
parsed = df['catalog_content'].apply(parse_product_details)
parsed_df = pd.DataFrame(parsed.tolist())

# Merge parsed columns into main DataFrame
df = pd.concat([df, parsed_df], axis=1)

# --- Show Results ---
print("\n✅ Sample Parsed Output:")
print(df[['catalog_content', 'brand', 'product_type', 'flavor', 'pack_count', 'weight']].head(10))
