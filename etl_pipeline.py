import pandas as pd
import json
import numpy as np
from sqlalchemy import create_engine

print("========================================")
print("ETL Pipeline")
print("========================================")
print("Starting Sales ETL Pipeline")

# ==========================================
#  MYSQL CONFIGURATION (Change 'your_password' here)
# ==========================================
# Format: mysql+pymysql://username:password@host:port/database_name
engine = create_engine('mysql+pymysql://root:Afrose2004@localhost:3306/sys')

# ==========================================
# 1. EXTRACT
# ==========================================
print(" Extracting data from sources")
# Use 'r' before the string (Raw string) to handle Windows backslashes properly
store_sales = pd.read_csv(r"C:\Users\ADMIN\Desktop\py.folders\store_sales.csv")
print("\n" + "="*40)
print("store_sales-C.S.V")
print("="*40)
print(store_sales)

# Using full path for JSON to avoid FileNotFoundError
with open(r"C:\Users\ADMIN\Desktop\py.folders\online_sales.json") as f:
    online_sales = json.load(f)
online_sales_df = pd.DataFrame(online_sales)
print("\n" + "="*40)
print(" online_sales-json")
print("="*40)
print(online_sales_df)

# 3. Extract MySQL (This replaces your old SQLite lines!)
sql_sales = pd.read_sql("SELECT * FROM previous_month_sales", engine)
print("\n" + "="*40)
print("sql_sales - MySQL Workbench")
print("="*40)
print(sql_sales)

# ==========================================
# 2. TRANSFORM
# ==========================================
print("\n Transforming and cleaning data")
combined_df = pd.concat([store_sales, online_sales_df, sql_sales], ignore_index=True)
combined_df.drop_duplicates(inplace=True)
combined_df.fillna(0, inplace=True)
print("\n" + "="*40)
print("Transforming and cleaning data ")
print("="*40)
print(combined_df.fillna(0, inplace=True))

combined_df['Total_Revenue'] = combined_df['Sales'] + combined_df['Profit']
print("\n" + "="*40)
print("Total_Revenue")
print("="*40)
print(combined_df['Total_Revenue'])

combined_df['Profit_Margin'] = np.where(combined_df['Sales'] == 0, 0, combined_df['Profit'] / combined_df['Sales'])
print("\n" + "="*40)
print("Profit_Margin")
print("="*40)
print(combined_df['Profit_Margin'])

#  CHECK THIS LINE: Make sure 'agg_df =' is exactly written like this
agg_df = combined_df.groupby(['Product', 'Region'])[['Sales', 'Profit', 'Total_Revenue']].sum().reset_index()

#  CHECK THIS LINE: Make sure 'agg_df' is spelled correctly here too
agg_df['Profit_Margin'] = np.where(agg_df['Sales'] == 0, 0, agg_df['Profit'] / agg_df['Sales'])

# ==========================================
# 3. LOAD
# ==========================================
print(" Loading processed data to destinations")
# =====   THE FINAL DATA  =====
print("\n" + "="*50)
print(" FINAL AGGREGATED DATA SHEET (Ready for Dashboard)")
print("="*50)
print(agg_df.to_string()) # .to_string() ensures all columns show up cleanly
print("="*50 + "\n")
# ==============================================================

# Save clean CSV copy
agg_df.to_csv(r"C:\Users\ADMIN\Desktop\py.folders\sales_pipeline_output.csv", index=False)
agg_df.to_sql('aggregated_sales', con=engine, if_exists='replace', index=False)
print()

print(" Sales ETL Pipeline Completed Successfully")

