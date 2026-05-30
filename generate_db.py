import sqlite3
import pandas as pd

# Connect to SQLite (creates the file automatically)
conn = sqlite3.connect('sales.db')

# Create sample data
sql_mock_data = {
       'Product': ['Laptop', 'Smartphone', 'Smartwatch', 'Headphones'],
       'Region': ['East', 'West', 'North', 'South'],
       'Sales': [1100, 750, 200, 120],
       'Profit': [250, 130, 50, 30]
   }
print("\n" + "="*40)
print("sql_mock_data")
print("="*40)
# Convert to DataFrame and save to SQL
df_sql = pd.DataFrame(sql_mock_data)
df_sql.to_sql('previous_month_sales', conn, if_exists='replace', index=False)

print(" Database 'sales.db' generated successfully!")
conn.close()
print(conn.close())