import pandas as pd
import requests
from bs4 import BeautifulSoup

print("\n--- Project 2: E-Commerce Price Scraper Engine ---")

target_url = "http://books.toscrape.com/catalogue/category/books/travel_2/index.html"
custom_headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

try:
    response = requests.get(target_url, headers=custom_headers)
    if response.status_code == 200:
        soup = BeautifulSoup(response.content, "html.parser")
        products = soup.find_all("article", class_="product_pod")
        
        scraped_products = []
        for product in products:
            title = product.h3.a["title"]
            raw_price = product.find("p", class_="price_color").text
            
            # Clean data and cast to absolute Integer
            cleaned_price = float(raw_price.replace("£", "").replace("Â", ""))
            integer_price_inr = int(cleaned_price * 100)
            scraped_products.append({
                "Product_Name": title,
                "Price_INR_Value": integer_price_inr,
                "Category_Tag": "Travel Retail"
            })
            # Store scraped data in DataFrame & display preview
        df_products = pd.DataFrame(scraped_products)
        print("\n[Success] Task 16 Complete: Scraped E-Commerce Portfolio Preview:")
        print(df_products.head(5)) # Top 5 rows terminal-la preview mattum kaddum
        
    else:
        print(f"Server rejected query parameters. Error Code: {response.status_code}")

except requests.exceptions.RequestException as error_log:
    print(f"Network Gateway Crash Exception: {error_log}")