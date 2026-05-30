import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sqlalchemy import create_engine
import os




# --------------------  LOAD DATA --------------------
# Pointing directly to your exact folder path and exact file name from screenshot
file_path = r'C:\Users\ADMIN\Desktop\py.folders\SALES_Performance_data_.csv.xlsx'


try:
    df = pd.read_excel(file_path)
    print(" Data file loaded successfully from your py.folders directory!")
except Exception as e:
    # Safe fallback if system decodes it internally via different parser engines
    df = pd.read_csv(file_path)
    print(" Data file loaded successfully via CSV engine fallback!")

print("\n" + "="*40)
print("DataSet")
print("="*40)
print(df.head())

# Display dataset properties
print("\n=== DATASET SUMMARY ===")
print(df.info())

# --------------------  DATA CLEANING --------------------

# Check for missing values
print("\n=== Check for missing values ===")
print(df.info())
print(df.isnull().sum())

# Remove rows with zero clicks (to avoid division errors)
# Filter out rows where Clicks are 0 to explicitly prevent division errors
print("\n===Remove rows with zero clicks ===")
df = df[df['Clicks'] > 0]
print(df.head())

# --------------------  FEATURE ENGINEERING --------------------
df['CTR'] = (df['Clicks'] / df['Impressions']) * 100
df['CPC'] = df['Spent'] / df['Clicks']
df['Conversion_Rate'] = (df['Approved_Conversion'] / df['Clicks']) * 100
df['CPA'] = df['Spent'] / df['Approved_Conversion'].replace(0, np.nan)
df['Clean_Spent'] = df['Spent'].round().astype(int)

#Click Through Rate (CTR)
df['CTR'] = (df['Clicks'] / df['Impressions']) * 100
print("\n" )
print("Click Through Rate (CTR)")
print("="*40)
print(df['CTR'])
print(df.head())

#Cost Per Click(CPC)
df['CPC'] = df['Spent'] / df['Clicks']
print("\n" )
print("Cost Per Click(CPC)")
print("="*40)
print(df['CPC'])
print(df.head())

#Conversion Rate
df['Conversion_Rate'] = (df['Total_Conversion'] / df['Clicks'].replace(0, np.nan)) * 100
df['Conversion_Rate'] = df['Conversion_Rate'].fillna(0).round().astype(int)
print("\n" )
print("Conversion Rate")
print("="*40)
print(df['Conversion_Rate'])
print(df.head())


#Cost Per Acquisition (CPA)
#df['CPA'] = (df['Spent'] / df['Total_Conversion'].replace(0, np.nan)).round(3)
df['CPA'] = df['Spent'] / df['Approved_Conversion'].replace(0, np.nan)

print("\n" )
print("Cost Per Acquisition (CPA)")
print("="*40)
print(df['CPA'])
print(df.head())
# Handle any remaining null values/blank spaces by filling them with 0
df = df.fillna(0)

df['Clean_Spent'] = df['Spent'].round().astype(int)
print("\n" )
print("'Clean_Spent")
print("="*40)
print(df['Spent'])
print(df.head())


# Export local processed backup Excel file
processed_excel_path = r'C:\Users\ADMIN\Desktop\py.folders\SALES_conversion_data_processed.xlsx'
df.to_excel(processed_excel_path, index=False)
print(f" Backup Excel dashboard source saved locally to: {processed_excel_path}")

# --------------------  DATABASE INTEGRATION LAYER (SQL STREAMING) --------------------
print("\n" + "="*50)
print(" DATABASE MAPPING & SQL STREAMING")
print("="*50)

# Filter criteria mapping selecting only required columns (Spent column removed)
required_columns = [
    'ad_id', 'xyz_campaign_id', 'fb_campaign_id', 'age', 'gender', 'interest', 
    'Impressions', 'Clicks', 'Clean_Spent', 'Total_Conversion', 'Approved_Conversion', 
    'CTR', 'Conversion_Rate', 'CPA'
]
df_sql = df[required_columns]

try:
    # Database connection engine string
    engine = create_engine('mysql+pymysql://root:Afrose2004@localhost:3306/campaign_db')
    
    # Stream records to table
    df_sql.to_sql('sales_performance', con=engine, if_exists='replace', index=False, chunksize=500)
    print( "SUCCESS! Only required columns loaded into SQL table 'sales_conversion' smoothly.")
    
except Exception as sql_err:
    print("\n" + "_____" * 20)
    print("DATABASE ERROR: DATA TRANSMISSION TO SQL FAILED!")
    print(f"REASON: {sql_err}")  # This captures and displays the exact system error
    print("___" * 20 + "\n")
# --------------------  CAMPAIGN PERFORMANCE --------------------
campaign_stats = df.groupby('xyz_campaign_id').agg({
    'Spent': 'sum',
    'Impressions': 'sum',
    'Clicks': 'sum',
    'Approved_Conversion': 'sum',
    'CPA': 'mean',
    'CTR': 'mean'
}).round(2)

print("\n=== CAMPAIGN PERFORMANCE ===")
print(campaign_stats)

# --------------------  GENDER PERFORMANCE --------------------
gender_stats = df.groupby('gender').agg({
    'CTR': 'mean',
    'Conversion_Rate': 'mean',
    'CPA': 'mean',
    'Approved_Conversion': 'sum'
}).round(2)

print("\n=== GENDER PERFORMANCE ===")
print(gender_stats)

# --------------------  AGE GROUP PERFORMANCE --------------------
age_stats = df.groupby('age').agg({
    'Spent': 'sum',
    'Approved_Conversion': 'sum',
    'CPA': 'mean',
    'CTR': 'mean'
}).round(2)

print("\n=== AGE GROUP PERFORMANCE ===")
print(age_stats)

# --------------------  INTEREST CODE PERFORMANCE --------------------
interest_stats = df.groupby('interest').agg({
    'Spent': 'sum',
    'Approved_Conversion': 'sum',
    'CPA': 'mean'
}).round(2)

top_interests = interest_stats.nlargest(10, 'Approved_Conversion')
print("\n=== TOP 10 INTERESTS ===")
print(top_interests)

# --------------------  VISUALIZATIONS --------------------
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# Figure 1: CPA by Campaign
plt.subplot(2, 2, 1)
campaign_stats['CPA'].plot(kind='bar', color=['#ff6b6b', '#4ecdc4', '#45b7d1'])
plt.title('Cost Per Acquisition by Campaign')
plt.ylabel('CPA ($)')
plt.xticks(rotation=0)


# Figure 2: CPA by Gender
plt.subplot(2, 2, 2)
gender_stats['CPA'].plot(kind='bar', color=['#3498db', '#e74c3c'])
plt.title('Cost Per Acquisition by Gender')
plt.ylabel('CPA ($)')
plt.xticks(rotation=0)

# Figure 3: CPA by Age Group
plt.subplot(2, 2, 3)
age_stats['CPA'].plot(kind='bar', color='#95a5a6')
plt.title('Cost Per Acquisition by Age Group')
plt.ylabel('CPA ($)')
plt.xticks(rotation=0)

# Figure 4: CTR vs Conversion Rate
plt.subplot(2, 2, 4)
scatter = plt.scatter(df['CTR'], df['Conversion_Rate'], 
                      c=df['CPA'], cmap='RdYlGn_r', alpha=0.6)
plt.colorbar(scatter, label='CPA ($)')
plt.xlabel('CTR (%)')
plt.ylabel('Conversion Rate (%)')
plt.title('CTR vs Conversion Rate (Color = CPA)')

plt.tight_layout()

# Save image format chart directly into your folder
#plt.savefig(r'C:\Users\ADMIN\Desktop\py.folders\sales_performance_analysis.png', dpi=300)
plt.show()

# -------------------- 9. KEY INSIGHTS --------------------
print("\n=== KEY INSIGHTS ===")
print(f"1. Best Campaign (Lowest CPA): {campaign_stats['CPA'].idxmin()} - ${campaign_stats['CPA'].min():.2f}")
print(f"2. Best Gender: {gender_stats['CPA'].idxmin()} - CPA: ${gender_stats['CPA'].min():.2f}")
print(f"3. Best Age Group: {age_stats['CPA'].idxmin()} - CPA: ${age_stats['CPA'].min():.2f}")
print(f"4. Total Spent: ${df['Spent'].sum():,.2f}")
print(f"5. Total Approved Conversions: {df['Approved_Conversion'].sum():,.0f}")
print(f"6. Overall CPA: ${df['Spent'].sum() / df['Approved_Conversion'].sum():.2f}")


