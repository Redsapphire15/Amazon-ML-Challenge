from transformers import pipeline

# Load pretrained model
pipe = pipeline("text2text-generation", model="google/flan-t5-base")  # CPU mode

def llm_extract_product_details(text):
    prompt = f"""
Extract the following product attributes from this item description: 
- brand name
- product type 
- flavor or variant 
- pack count 
- weight or volume 

 The brand name is contained in the first words of the input.
   The brand name may contain multiple words and is always a proper noun like "Salerno". 
   The brand name might also have special characters like apostrophes.
   The brand name is usually a word that you would find in a dictionary of company names or a word which is not known to you. In case you encounter a word that is not known by you, classify it as the brand name. 
   If any attribute is missing, use null. 
   Usually the product type is a common grocery item like cookies, herbs, sauce, soup, snack, cereal, chips, candy, juice, drink, bowl, pasta, powder, mix, bar, cracker, seasoning, cooking wine, etc. 
   The product type does not contain numbers.
     The product type does not contain an apostrophe.
       The flavor is often an adjective like original, creamy, spicy, mild, green, chocolate, etc.
        The pack count is given as "pack of N" or "N pack". The pack count does not have any units like oz, ounce, ounces, fl, lb, g or kg. 
        The weight is usually given in oz, ounce, ounces, fl, lb, g, kg. 
        Product: "{text}"
"""

    response = pipe(prompt, max_length=1024, max_new_tokens=1024, do_sample=False)[0]['generated_text']
    return response



# Example
text = "Judee’s Blue Cheese Powder 11.25 oz - Gluten-Free and Nut-Free - Use in Seasonings and Salad Dressings - Great for Dips, Spreads and Sauces - Made in USA"
print(llm_extract_product_details(text))
