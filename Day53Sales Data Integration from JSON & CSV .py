
import json
import pandas as pd
# =====================================================================
# STEP 0: Automatically Generate Mock Data (For instant testing)
# =====================================================================
# 1. Creating the base CSV data with an intentional duplicate row
csv_mock_data = """Region,Sales,Quantity
North,1500,12
South,2300,15
East,850,5
West,3100,22
North,1500,12"""

with open("sales_data.csv", "w") as f:
    f.write(csv_mock_data.strip())

# 2. Creating the JSON data with intentional casing and missing value issues
json_mock_data = [
    {"Region": "north", "Sales": 420, "Quantity": 3},
    {"Region": "South", "Sales": None, "Quantity": 8},
    {"Region": "East ", "Sales": 2900, "Quantity": 18}
]

with open("additional_sales.json", "w") as f:
    json.dump(json_mock_data, f, indent=4)

print(" 'sales_data.csv' and 'additional_sales.json' created successfully\n")        

# =====================================================================
# STEPS 1 - 7: Load CSV and JSON Data
# =====================================================================
print("--- [Loading Data] ---")

# Step 2: Load CSV Data
sales_csv = pd.read_csv("sales_data.csv")
print("\n[Initial CSV Dataset]:")
print(sales_csv)

# Step 5 - 7: Load JSON Data and Convert to DataFrame
with open("additional_sales.json") as f:
    sales_json = json.load(f)
sales_json_df = pd.DataFrame(sales_json)

print("\n[Initial JSON Dataset]:")
print(sales_json_df)
print("-" * 50)

# =====================================================================
# STEPS 8 - 9: Combine DataFrames
# =====================================================================
print("\n--- [Combining Data] ---")

# Step 9: Combine dataframes vertically using concat
combined_df = pd.concat([sales_csv, sales_json_df], ignore_index=True)
print("\n[Raw Combined DataFrame (Before Cleaning)]:")
print(combined_df)
print("-" * 50)

# =====================================================================
# STEP 10: Clean Data (Duplicates, Missing Values, Standardization)
# =====================================================================
print("\n--- [Cleaning Data] ---")

# 1. Remove duplicates
combined_df = combined_df.drop_duplicates()

# 2. Handle missing values (Fill NaN with the column average as an integer)
mean_sales = int(combined_df['Sales'].mean())
combined_df['Sales'] = combined_df['Sales'].fillna(mean_sales)

# 3. Standardize column data (Remove extra trailing spaces and fix lowercase names)
combined_df['Region'] = combined_df['Region'].str.strip()
combined_df['Region'] = combined_df['Region'].str.title()

# 4. Standardize clean data types (Forcing Integer formats)
combined_df['Sales'] = combined_df['Sales'].astype('int32')
combined_df['Quantity'] = combined_df['Quantity'].astype('int32')

print("\n[Final Cleaned & Integrated Dataset]:")
print(combined_df)
print("-" * 50)

# =====================================================================
# EXPORT STEPS 2 - 4: Export Cleaned Data
# =====================================================================
print("\n--- [Exporting Data] ---")

# Step 3: Export to CSV
combined_df.to_csv("final_sales.csv", index=False)

# Step 4: Export to JSON
combined_df.to_json("final_sales.json", orient="records", indent=4)

print(" 'final_sales.csv' and 'final_sales.json' successfully exported to your workspace")
print(" Outcome: A unified dataset ready for analysis or dashboard creation")