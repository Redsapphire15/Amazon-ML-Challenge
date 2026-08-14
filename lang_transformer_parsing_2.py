from transformers import pipeline
from huggingface_hub import login

login("")

# --- Use a strong instruction-tuned model ---
pipe = pipeline(
    "text2text-generation",
    model="google/flan-t5-large",  # ~3B params, fast and high quality
    device_map="auto"
)

def llm_extract_product_details(text, brand_pred):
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
        temperature=0.0,  # deterministic
        do_sample=False
    )[0]['generated_text']

    # Optional cleanup: get only JSON portion if model adds extra text
    start = response.find("{")
    end = response.rfind("}") + 1
    if start != -1 and end != -1:
        response = response[start:end]
    return response


# Example usage
text = "Bear Creek Hearty Soup Bowl, Creamy Chicken with Rice, 1.9 Ounce, Pack of 6"
brand_pred = ""
print(llm_extract_product_details(text, brand_pred))
