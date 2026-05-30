import pandas as pd
import numpy as np
#Define Objective & Identify Sources (Primary Feedback)
project_name = "Customer Feedback Data Collection"
objective = "Measure customer satisfaction for products to identify operational pain points"
source_type = "Primary Data (Direct Customer Inputs)"

print(f"Project: {project_name}\nObjective: {objective}\nSource: {source_type}\n" + "="*50)

#Simulating Exported/Downloaded Data Structure from Online Forms
raw_survey_data = {
    'Respondent_ID': list(range(1, 51)),
    'Product_Category': [
        'Clothing', 'Electronics', 'Home Decor', 'Clothing', 'Electronics', 'Footwear', 'clothing', 'Home Decor', 'Electronics', 'Footwear',
        'Clothing', 'Electronics', 'Home Decor', 'Footwear', 'Clothing', 'Electronics', 'Home Decor', 'Footwear', 'clothing', 'Electronics',
        'Home Decor', 'Footwear', 'Clothing', 'Electronics', 'Home Decor', 'Footwear', 'Clothing', 'Electronics', 'Home Decor', 'Footwear',
        'clothing', 'Electronics', 'Home Decor', 'Footwear', 'Clothing', 'Electronics', 'Home Decor', 'Footwear', 'Clothing', 'Electronics',
        'Home Decor', 'Footwear', 'Clothing', 'Electronics', 'Home Decor', 'Footwear', 'Clothing', 'Electronics', 'Home Decor', 'Footwear'
    ],
    'Rating': [
        5, 2, 4, 1, 5, 3, 4, 5, np.nan, 2,
        5, 4, 3, 5, 2, 1, 4, 4, 5, 3,
        np.nan, 1, 4, 5, 2, 4, 3, 4, 5, 5,
        2, 1, 4, 3, 5, 5, 1, 4, 4, 2,
        5, np.nan, 3, 4, 3, 5, 1, 5, 4, 2
    ],
    'Purchase_Channel': [
        'Online', 'In-store', 'Online', 'In-store', 'Online', 'Online', 'In-store', 'Online', 'Online', 'In-store',
        'Online', 'Online', 'In-store', 'Online', 'Online', 'In-store', 'Online', 'In-store', 'Online', 'Online',
        'In-store', 'Online', 'In-store', 'Online', 'Online', 'Online', 'In-store', 'Online', 'In-store', 'Online',
        'Online', 'In-store', 'Online', 'In-store', 'Online', 'Online', 'In-store', 'Online', 'Online', 'In-store',
        'Online', 'Online', 'In-store', 'Online', 'Online', 'In-store', 'Online', 'Online', 'In-store', 'Online'
    ]
}

#print("\n" + "="*40)
#print("raw_survey_data")
#print("="*40)
#print(raw_survey_data)

#Store data in initial structured DataFrame format
df_raw = pd.DataFrame(raw_survey_data)
print("\n" + "="*40)
print("df_raw")
print("="*40)
print(df_raw)

# Let's intentionally duplicate a record to demonstrate Task 16 cleaning
df_raw = pd.concat([df_raw, df_raw.iloc[[0]]], ignore_index=True) 
print("\n" + "="*40)
print("Raw Input Shape (with anomalies & duplicate)")
print("="*40)
print(df_raw.shape)
#print(f"Raw Input Shape (with anomalies & duplicate): {df_raw.shape}")

#Data Cleaning & Pre-processing
print("\n" + "="*40)
print("Data Cleaning & Pre-processing")
print("="*40)
print("\n--- Starting Data Cleaning Pipeline ---")

#Check for missing values
missing_counts = df_raw['Rating'].isnull().sum()
print(f"Missing Values Found in 'Rating' Column: {missing_counts}")

#Remove duplicate records
initial_count = len(df_raw)
df_deduped = df_raw.drop_duplicates()
print(f"Removed {initial_count - len(df_deduped)} duplicate record(s).")

## Cleaning Step: Drop rows with completely blank rating values
df_cleaned = df_deduped.dropna(subset=['Rating']).copy()

#Validate data accuracy & fix text casing inconsistencies
# ('clothing' values merged perfectly into 'Clothing')
df_cleaned['Product_Category'] = df_cleaned['Product_Category'].str.strip().str.title()

print("\n" + "="*40)
print("Cleaned Data - Category")
print("="*40)
print(df_cleaned['Product_Category'])

# Fix rating data type strictly to absolute integers (Retail standards)
df_cleaned['Rating'] = df_cleaned['Rating'].astype(int)
print("\n" + "="*40)
print("Cleaned Data - Rating")
print("="*40)
print(df_cleaned['Rating'])


#  Prepare final processed dataset for downstream analysis
df_final = df_cleaned.reset_index(drop=True)
print(f"Final Cleaned Dataset Shape for Analysis: {df_final.shape}")

print("\n--- Analytical Metric Computations ---")

# Calculate overall retail metric: CSAT % (Ratings >= 4)
total_valid = len(df_final)
promoters = len(df_final[df_final['Rating'] >= 4])
csat_percentage = int((promoters / total_valid) * 100)
print(f"Store Overall CSAT Score: {csat_percentage}%")

# Calculate average rating per product category (Formatted as whole numbers)
category_performance = df_final.groupby('Product_Category')['Rating'].mean().round().astype(int).reset_index()
category_performance.columns = ['Product Category', 'Average Rating']
print("\n", category_performance.to_string(index=False))

# Task 19: Document summary overview 
print("\n" + "="*50)
print("METADATA DOCUMENTATION:")
print(f"- Data Pipeline Status: Active & Validated")
print(f"- Processing Engine: Python Pandas Stack")
print(f"- Final Records Maintained: {total_valid} rows")
print("="*50)