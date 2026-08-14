import pytesseract
from PIL import Image
import cv2
import numpy as np

# --- Optional: set path manually if not auto-detected ---
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def extract_text_from_image(image_path, preprocess=True):
    """
    Reads an image and extracts text using OCR.
    """
    # Load image
    img = cv2.imread(image_path)

    if preprocess:
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Apply threshold to remove noise
        # gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        # Optional: blur slightly to remove noise
        # gray = cv2.medianBlur(gray, 3)
        img = gray

    # Convert to PIL for pytesseract
    pil_img = Image.fromarray(img)

    # Perform OCR
    text = pytesseract.image_to_string(pil_img)

    return text.strip()

# Example usage:
if __name__ == "__main__":
    image_path = "/home/kavin/Downloads/68e8d1d70b66d_student_resource/student_resource/src/testimg.png"  # replace with your image file path
    extracted_text = extract_text_from_image(image_path)
    print("🧾 Extracted Text:\n")
    print(extracted_text)
