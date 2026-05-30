
import json
import pandas as pd
from sqlalchemy import create_engine

# =====================================================================
# STEP 0: Automatically Generate Sample Raw Files for Testing
# =====================================================================

# 1. Generating mock CSV data with Sales and Profit columns
csv_mock_data = """Region,Sales,Profit,Quantity
North,5000,1200,12
South,8000,2400,15
East,3000,450,5
West,9500,2850,22
North,5000,1200,12"""  # Intentional duplicate row

with open("sales_jan.csv", "w") as f:
    f.write(csv_mock_data.strip())

# Generating mock JSON data with a missing value (None) to test fillna(0)
json_mock_data = [
    {"Region": "North", "Sales": 4000, "Profit": 800, "Quantity": 10},
    {"Region": "South", "Sales": 6000, "Profit": None, "Quantity": 14},
    {"Region": "West", "Sales": 7500, "Profit": 1875, "Quantity": 11}
]

with open("sales_additional.json", "w") as f:
    json.dump(json_mock_data, f, indent=4)

print(" Mock files 'sales_jan.csv' and 'sales_additional.json' created successfully\n")

# =====================================================================
# 1. EXTRACT PHASE
# =====================================================================
print("--- [1. EXTRACT PHASE] Reading data from multiple sources ---")

# Extract CSV
sales_csv = pd.read_csv("sales_jan.csv")
print("\n[Extracted CSV Dataset]:")
print(sales_csv)

# Extract JSON
with open("sales_additional.json") as f: 
    sales_json = json.load(f) 
sales_json_df = pd.DataFrame(sales_json)

print("\n[Extracted JSON Dataset]:")
print(sales_json_df)
print("-" * 60)

# =====================================================================
#  TRANSFORM PHASE
# =====================================================================
print("\n--- [2. TRANSFORM PHASE] Cleaning and calculating metrics ---")

# Transform: Combine datasets
combined_df = pd.concat([sales_csv, sales_json_df], ignore_index=True)
print("\n[Combined DataFrame (Before Cleaning and Calculations)]:")
print(combined_df)

# Transform: Clean data
combined_df.drop_duplicates(inplace=True) 
combined_df.fillna(0, inplace=True)

#Transform: Create calculated field (Profit_Margin)
# Adding a minor safety rule to avoid dividing by 0 if Sales equals 0
combined_df['Profit_Margin'] = combined_df['Profit'] / combined_df['Sales']
combined_df['Profit_Margin'] = combined_df['Profit_Margin'].fillna(0)

print("\n[Transformed DataFrame (After Cleaning & Profit Margin Calculation)]:")
print(combined_df)
print("-" * 60)

# =====================================================================
# 3. LOAD PHASE
# =====================================================================
print("\n--- [3. LOAD PHASE] Exporting data to targets ---")

# Load: Save to CSV
combined_df.to_csv("cleaned_sales.csv", index=False)
print(" Data exported to file: 'cleaned_sales.csv'")


# =====================================================================
# 3. LOAD PHASE: Connecting and Loading into MySQL Database Server
# =====================================================================
print("--- Loading Data directly into MySQL Database Server ---")

# Replace 'root' and 'your_password' with your Workbench login details
# Make sure the database 'sales_data' already exists in your Workbench, or use an existing one!
engine = create_engine('mysql+pymysql://root:Afrose2004@localhost:3306/sales_data') 

# Loading DataFrame straight to MySQL Table named 'sales_table'
combined_df.to_sql('sales_table', con=engine, if_exists='replace', index=False)

print(" Data pipeline loaded successfully into MySQL inside table 'sales_table'")
print("-" * 60)

print(" Data written to table 'sales' inside database: 'sales_data.db'")

print("\ ETL Pipeline Completed Successfully")

