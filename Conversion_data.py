import pandas as pd
import numpy as np
from sqlalchemy import create_engine
import matplotlib.pyplot as plt
import seaborn as sns

print("\n" + "="*50)
print(" Reading raw CSV data file")
print("="*50)
#  Load the uploaded CSV file into a pandas DataFrame
df = pd.read_csv('Conversion_Data.csv')
print(df.head())
print(df.tail())

#  Round Spent column values and convert to pure whole integers (No Decimals)
#  Data Formatting: 'Spent' metrics are raw whole integers
print("\n" + "="*50)
print("Data Cleaning ")
print("="*50)

df['Clean_Spent'] = df['Spent'].round().astype(int)
print("Clean Spent")
print(df['Clean_Spent'] )

print("\n" + "="*50)
print("PROJECT 1: SALES CONVERSION ANALYSIS")
print("="*50)

print("\n" + "="*40)
print("Funnel Framework Calculations")
print("="*40)

# Funnel Framework Calculations
total_impressions = int(df['Impressions'].sum())
print("\n" )
print("Total Impression")
print(total_impressions)

total_clicks = int(df['Clicks'].sum())
print("\n" )
print("Total_Clicks")
print(total_clicks)

total_conversions = int(df['Total_Conversion'].sum())
print("\n" )
print("Total Conversion")
print(total_conversions)

total_approved_sales = int(df['Approved_Conversion'].sum())
print("\n" )
print("Toatal Approves sales")
print(total_approved_sales)

print("\n" + "="*40)
print("Metrics calculated as clean integers")
print("="*40)

# Metrics calculated as clean integers

#Click Through Rate (CTR)
df['CTR'] = ((df['Clicks'] / df['Impressions'])*100).round(3)
print("\n" )
print("Click Through Rate (CTR)")
print("="*40)
print(df['CTR'])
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
df['CPA'] = (df['Spent'] / df['Total_Conversion'].replace(0, np.nan)).round(3)
print("\n" )
print("Cost Per Acquisition (CPA)")
print("="*40)
print(df['CPA'])
print(df.head())
# Handle any remaining null values/blank spaces by filling them with 0
df = df.fillna(0)

print("  Saving processed data locally as an Excel file")
# Exporting backup file for Power BI / Tableau visualization steps later
df.to_excel('SALES_conversion_data_processed.xlsx', index=False)
print(" Processed Excel File Saved Successfully")


#  Database connection configuration setup
# Select only required columns for SQL (Spent column is removed here)
required_columns = [
    'ad_id', 'xyz_campaign_id', 'fb_campaign_id', 'age', 'gender', 'interest', 
    'Impressions', 'Clicks', 'Clean_Spent', 'Total_Conversion', 'Approved_Conversion', 
    'CTR', 'Conversion_Rate', 'CPA'
]

# Filtering the dataframe with only requested columns
df_sql = df[required_columns]

print("\n" + "="*40)
print(" Loading clean data into the SQL database table")
print("="*40)

# Database connection configuration setup
engine = create_engine('mysql+pymysql://root:Afrose2004@localhost:3306/marketing_db')

# Stream data into SQL table using the filtered dataframe (df_sql)
df_sql.to_sql('sales_conversion', con=engine, if_exists='replace', index=False, chunksize=500)

print(" SUCCESS! Only required columns loaded into SQL table 'sales_conversion' smoothly")


# =========================================================================
#  GLOBAL RC_PARAMS CONFIGURATION (SAFE BACKGROUND SETUP)
# =========================================================================
df['Click_to_Lead_Rate'] = ((df['Total_Conversion'] / df['Clicks'].replace(0, np.nan)) * 100).fillna(0)
BROWN_DARK = "#4A2E1B"      
BROWN_MEDIUM = "#8B5A2B"    
GOLD_LIGHT = "#E3A857"      
GOLD_DARK = "#CD7F32"       
BG_CREAM = "#FAF6F0"

# global custom rcParams 
plt.rcParams['figure.figsize'] = (11, 7)         # Autochart window sizing
plt.rcParams['figure.facecolor'] = BG_CREAM      # Outer layout frame color
plt.rcParams['axes.facecolor'] = BG_CREAM        # Inside graph grid base color
plt.rcParams['font.size'] = 11                    # Default font engine scaling
plt.rcParams['text.color'] = BROWN_DARK          # Text color override
plt.rcParams['axes.labelcolor'] = BROWN_DARK     # Axis labeling color
plt.rcParams['xtick.color'] = BROWN_DARK         # X-axis ticks text color
plt.rcParams['ytick.color'] = BROWN_DARK         # Y-axis ticks text color

# =========================================================================
# CHART 1: Top 10 Interest Segments by ROI (Scatter Plot - Perfect Version)
# =========================================================================
interest_agg = df.groupby('interest').agg(
    Total_Sales=('Approved_Conversion', 'sum'),
    Total_Spent=('Clean_Spent', 'sum')
).reset_index()

#interest_agg = df.groupby('interest').agg(
    #Total_Sales=('Approved_Conversion', 'sum'),
    #Total_Spent=('Clean_Spent', 'sum')
#).reset_index()

# Cost per sale metric equation: Cost = Spent / Approved_Conversion
interest_agg['Cost_Per_Sale'] = (interest_agg['Total_Spent'] / interest_agg['Total_Sales'].replace(0, np.nan)).round(2)
interest_agg = interest_agg.dropna().sort_values(by='Cost_Per_Sale').head(10)

vibrant_colors = [
    "#E53935",  # 1. Pure Red
    "#4CAF50",  # 2. Pure Green
    "#FB8C00",  # 3. Pure Orange
    "#FDD835",  # 4. Pure Yellow
    "#8E24AA",  # 5. Pure Purple
    "#FF6B6B",  # 6. Vibrant Coral Red
    "#81C784",  # 7. Light Mint Green
    "#FFB74D",  # 8. Bright Peach Orange
    "#FFF176",  # 9. Pastel Yellow
    "#BA68C8"   # 10. Lavender Purple
]
#  the number of colors needed matching unique interest count
num_unique_interests = len(interest_agg['interest'].unique())
custom_palette = vibrant_colors[:num_unique_interests]


# Main Scatter Plot
sns.scatterplot(
    data=interest_agg, x='Cost_Per_Sale', y='Total_Sales', hue='interest',
    palette=custom_palette, s=350, edgecolor=BROWN_DARK, linewidth=2,
    legend=True  
)

# Strict Padding Space Control for Circles to avoid crowding
x_min, x_max = interest_agg['Cost_Per_Sale'].min(), interest_agg['Cost_Per_Sale'].max()
y_min, y_max = interest_agg['Total_Sales'].min(), interest_agg['Total_Sales'].max()

plt.xlim(x_min - 2, x_max + 3)    
plt.ylim(y_min - 15, y_max + 25)  

# Place Legend cleanly on the side
plt.legend(title='Interest ID Codes', bbox_to_anchor=(1.02, 1), loc='upper left')

plt.title('1. Top 10 Interests: Cost Per Sale vs Total Sales Volume', fontsize=13, fontweight='bold', pad=20)
plt.xlabel('Cost Per Closed Sale (Lower is Higher ROI)', fontsize=11, fontweight='bold')
plt.ylabel('Total Approved Sales Volume Count', fontsize=11, fontweight='bold')

plt.tight_layout()
#plt.savefig('01_Interest_ROI_Scatter.png', dpi=300)
#plt.close()
plt.show()

print(" 01_Interest_ROI_Scatter.png")

# =========================================================================
# CHART 2: Conversion Funnel Efficiency Drop-Off - BOXPLOT 
# =========================================================================
# Standard Corporate Brown and Gold Colors!
sns.boxplot(
    data=df, x='xyz_campaign_id', y='Click_to_Lead_Rate', 
    palette=[BROWN_MEDIUM, GOLD_DARK, GOLD_LIGHT], hue='xyz_campaign_id', legend=False
)

plt.title('2. Funnel Efficiency: Click-to-Lead Rate % Variation Distribution', fontsize=13, fontweight='bold', pad=20)
plt.xlabel('Campaign Identification Code (xyz_campaign_id)', fontsize=11, fontweight='bold')
plt.ylabel('Click-to-Lead Conversion Efficiency (%)', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('02_Funnel_Efficiency_Boxplot.png', dpi=300)
#plt.close()
plt.show()


# =========================================================================
# CHART 3: Most Expensive Ads that Failed to Sell - HISTOGRAM 
# =========================================================================
failed_ads = df[(df['Approved_Conversion'] == 0) & (df['Clean_Spent'] > 0)]
fig, ax3 = plt.subplots()

sns.histplot(
    data=failed_ads, x='Clean_Spent', bins=25, color=BROWN_MEDIUM, kde=True, ax=ax3
)
# Find the exact minimum spend and set it as the starting point of X-axis
min_spend = failed_ads['Clean_Spent'].min()
max_spend = failed_ads['Clean_Spent'].max()
plt.xlim(min_spend, max_spend + 5)

for container in ax3.containers:
   ax3.bar_label(container, fmt='%g', padding=3, fontsize=9, color=BROWN_DARK, fontweight='bold')

plt.title('3. Frequency Distribution of Wasteful Spend on Failed Ads', fontsize=13, fontweight='bold', pad=20)
plt.xlabel('Money Wasted per Individual Ad (Clean_Spent with 0 Sales)', fontsize=11, fontweight='bold')
plt.ylabel('Count / Density of Failed Ads', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('03_Failed_Ads_Histogram.png', dpi=300)
#plt.close()
plt.show()

# =========================================================================
# CHART 4: Top 10 Most Successful Ads - BAR CHART (VIBRANT MULTI-COLOR)
# =========================================================================
top_ads_grouped = df.groupby(['ad_id', 'xyz_campaign_id']).agg(
    Total_Sales=('Approved_Conversion', 'sum')
).reset_index()

# Sort by Sales and pick Top 10 H Ads
successful_ads = top_ads_grouped.sort_values(by='Total_Sales', ascending=False).head(10)
successful_ads['ad_id'] = successful_ads['ad_id'].astype(str)

# Initialize subplots safely
fig, ax4 = plt.subplots()

# 💡 ONLY BROWN SHADES: Creating a clean 10-color Dark Espresso to Rich Bronze gradient palette
brown_gradient = sns.blend_palette(["#3E2723", "#5D4037", "#8D6E63", "#A1887F"], n_colors=10)

# Main Bar Chart (Plotting Ad ID vs Total Sales)
sns.barplot(
    data=successful_ads, x='ad_id', y='Total_Sales', 
    palette=brown_gradient, hue='ad_id', legend=False, ax=ax4,
    edgecolor=BROWN_DARK, linewidth=1.5
)

# Data Labels: Exact sales count
for container in ax4.containers:
    ax4.bar_label(container, fmt='%d', padding=4, fontsize=10, color=BROWN_DARK, fontweight='bold')

plt.title('4. Top 10 Ads: Total Closed Sales Volume per Ad ID', fontsize=13, fontweight='bold', pad=20)
plt.xlabel('Individual Advertisement Identification Code (ad_id)', fontsize=11, fontweight='bold')
plt.ylabel('Total Closed Sales Count (Total_Sales)', fontsize=11, fontweight='bold')

# Rotate the long Ad ID names to avoid crashing into each other
plt.xticks(rotation=25, ha='right')

# Extra Breathing space on top to prevent text clipping
y_max = successful_ads['Total_Sales'].max()
plt.ylim(0, y_max + 3)

plt.tight_layout()
plt.savefig('04_Successful_Ads_BarChart.png', dpi=300)
plt.show()

#-------------------- 10. EXPORT CLEAN DATA --------------------
df.to_csv(r'C:\Users\ADMIN\Desktop\py.folders\cleaned_sales_data.csv', index=False)
print("\n Success! Cleaned file exported cleanly as 'cleaned_Sales_Conversion_data.csv'")

# Key Executive Insights Display Block
total_spent_amt = int(df['Spent'].sum())
overall_cpa_val = int(round(total_spent_amt / total_conversions)) if total_conversions > 0 else 0
print(f"""
 CORE FUNNEL INSIGHTS REPORT:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Total Audience Impressions  : {total_impressions:,}
• Total Driven Traffic Clicks : {total_clicks:,}
• Click-Through Rate (CTR)    : {int(round((total_clicks/total_impressions)*100))}%
• Core Conversion Actions     : {total_conversions:,}
• Funnel Conversion Rate %    : {int(round((total_conversions/total_clicks)*100))}%
• Total Ad Budget Spend       : INR {total_spent_amt:,}
• Net Cost Per Acquisition    : INR {overall_cpa_val:,}
""")
print(" Project 1 Sales Conversion Analysis Completed.")

