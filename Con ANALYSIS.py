# =====================================================================
# PROJECT 1: SALES CONVERSION ANALYSIS
# Focus: Marketing Funnel Performance & Digital Ad Metrics
# =====================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 1. Load Data
df = pd.read_csv('Conversion_Data.csv')
print("\n" + "="*50)
print("Dataset")
print("="*50)
print(df.head())

# Data Formatting: 'Spent' metrics are raw whole integers
df['Spent'] = df['Spent'].round().astype(int)
print("\n" + "="*50)
print("Spent")
print("="*50)
print(df['Spent'])

# Refined Theme Configuration (Brown & Golden-Yellow Palette)
#BROWN = "#5C4033"
#GOLDEN_YELLOW = "#FFC72C"
#LIGHT_BG = "#FDFBF7"
#ACCENT_ORANGE = "#CD7F32"
#ACCENT_GOLD = "#DAA520"

#sns.set_theme(style="whitegrid")
#plt.rcParams['figure.facecolor'] = LIGHT_BG
#plt.rcParams['axes.facecolor'] = LIGHT_BG

print("\n" + "="*50)
print("PROJECT 1: SALES CONVERSION ANALYSIS RUNNING")
print("="*50)

print("\n" + "="*40)
print("Funnel Framework Calculations")
print("="*40)


# 2. Funnel Framework Calculations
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
print(df['CTR'])

#Conversion Rate
df['Conversion_Rate'] = (df['Total_Conversion'] / df['Clicks'].replace(0, np.nan)) * 100
df['Conversion_Rate'] = df['Conversion_Rate'].fillna(0).round().astype(int)
print("\n" )
print("Conversion Rate")
print(df['Conversion_Rate'])

#Cost Per Acquisition (CPA)
df['CPA'] = (df['Spent'] / df['Total_Conversion'].replace(0, np.nan)).round(3)
print("\n" )
print("Cost Per Acquisition (CPA)")
print(df['CPA'])

