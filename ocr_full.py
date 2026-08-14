import pandas as pd
from pathlib import Path
from paddleocr import PaddleOCR
from PIL import Image, ImageDraw
import math
import os

# -----------------------------
# CONFIGURATION
# -----------------------------
DATASET_PATH = Path("/home/hp/Workspace/projects/68e8d1d70b66d_student_resource/student_resource/dataset/train.csv")
IMAGE_DIR = Path("/home/hp/Workspace/projects/68e8d1d70b66d_student_resource/student_resource/images")
OUTPUT_DIR = Path("ocr_output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_SPLITS = 5                # Split dataset into 5 equal parts
PART_TO_RUN = 4               # <<< CHANGE THIS (1 to 5) >>>
assert 1 <= PART_TO_RUN <= NUM_SPLITS, "PART_TO_RUN must be between 1 and 5"

# -----------------------------
# LOAD & SPLIT CATALOGUE
# -----------------------------
catalogue = pd.read_csv(DATASET_PATH)

# Extract item name from catalog content
def extract_item_name(text):
    if isinstance(text, str) and "Item Name:" in text:
        part = text.split("Item Name:")[1]
        if "\\nBullet" in part:
            part = part.split("\\nBullet")[0]
        return part.strip()
    return text.strip() if isinstance(text, str) else ""

catalogue["item_name"] = catalogue["catalog_content"].apply(extract_item_name)

# Extract image filename from link
def extract_image_filename(link):
    if isinstance(link, str):
        return os.path.basename(link.strip())
    return None

catalogue["image_filename"] = catalogue["image_link"].apply(extract_image_filename)

# Split dataset into N parts
split_size = math.ceil(len(catalogue) / NUM_SPLITS)
start_idx = (PART_TO_RUN - 1) * split_size
end_idx = start_idx + split_size
catalogue_split = catalogue.iloc[start_idx:end_idx].reset_index(drop=True)

print(f"📄 Running OCR on part {PART_TO_RUN}/{NUM_SPLITS} "
      f"({len(catalogue_split)} entries from index {start_idx} to {end_idx-1})")

# -----------------------------
# INITIALIZE OCR
# -----------------------------
ocr = PaddleOCR(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    lang='en'
)

# -----------------------------
# OCR LOOP
# -----------------------------
ocr_data = []

for idx, row in catalogue_split.iterrows():
    image_filename = row["image_filename"]
    item_name = row["item_name"]

    print(f"\nProcessing {idx+1}/{len(catalogue_split)} | File: {image_filename}")
    image_path = IMAGE_DIR / image_filename

    if not image_path.exists():
        print(f"⚠️ Image not found: {image_path}")
        ocr_data.append({
            "image_filename": image_filename,
            "text": "",
            "x_min": 0,
            "y_min": 0,
            "x_max": 0,
            "y_max": 0,
            "confidence": 0.0
        })
        continue

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    results = ocr.predict(str(image_path))
    found_text = False

    for res in results:
        boxes = res.get("dt_polys", [])
        texts = res.get("rec_texts", [])
        scores = res.get("rec_scores", [])

        for box, text, score in zip(boxes, texts, scores):
            found_text = True
            x_coords = [pt[0] for pt in box]
            y_coords = [pt[1] for pt in box]
            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)

            ocr_data.append({
                "image_filename": image_filename,
                "text": text,
                "x_min": x_min,
                "y_min": y_min,
                "x_max": x_max,
                "y_max": y_max,
                "confidence": float(score)
            })

            # Draw box and text
            draw.line([tuple(pt) for pt in box + [box[0]]],
                      fill=(255, 0, 0), width=2)
            draw.text((x_min, y_min - 10), text, fill=(255, 0, 0))

    if not found_text:
        ocr_data.append({
            "image_filename": image_filename,
            "text": "",
            "x_min": 0,
            "y_min": 0,
            "x_max": 0,
            "y_max": 0,
            "confidence": 0.0
        })

    image.save(OUTPUT_DIR / f"{image_filename.replace('.jpg', '')}_part{PART_TO_RUN}_ocr.jpg")

# -----------------------------
# SAVE OCR RESULTS
# -----------------------------
ocr_df = pd.DataFrame(ocr_data)
ocr_csv_path = OUTPUT_DIR / f"ocr_results_part{PART_TO_RUN}.csv"
ocr_df.to_csv(ocr_csv_path, index=False)

print(f"\n✅ Finished OCR for part {PART_TO_RUN}/{NUM_SPLITS}")
print(f"💾 Results saved at: {ocr_csv_path}")
