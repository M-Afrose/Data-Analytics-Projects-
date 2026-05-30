import pandas as pd
from sqlalchemy import create_engine
import os

# 1. Path Settings
desktop = os.path.join(os.path.join(os.environ['USERPROFILE']), 'Desktop')
# File Name  'transaction' (CSV format)
file_name = 'transaction.csv' 
file_path = os.path.join(desktop, 'BI_Agent_Final', file_name) 

# 2. Connection String
# Password: Afrose2004 | Database: retail_bi_agent_db
engine = create_engine('mysql+mysqlconnector://root:Afrose2004@localhost/retail_bi_agent_db')

print(f" Reading file from: {file_path}")

try:
    # 3. Reading the CSV file
    df = pd.read_csv(file_path)
    
    # 4. Moving to SQL (Table name 'transactions')
    df.to_sql('transactions', con=engine, if_exists='replace', index=False)
    
    print(" SUCCESS Data moved to MySQL table named 'transactions'.")
    
    # 5. Verification
    row_count = pd.read_sql("SELECT COUNT(*) FROM transactions", engine)
    print(f"Total Rows Imported Successfully: {row_count.iloc[0,0]}")

except Exception as e:
    print(f" Error occurred: {e}")