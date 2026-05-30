# Customer Segmentation (Clustering)
#ECOMM Data For Customer Segmentation Clustering 

# ==============================
#  Import Libraries
# ==============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler #Feature Scaling
from sklearn.cluster import KMeans #Customer Segmentation (similarities)

# ==========================================
#  LOAD THE DATA
# ==========================================
file_path ='ECOMM_DATA.xlsx'
df = pd.read_excel(file_path, sheet_name='Orders_Analysis')
print("\n" + "="*40)
print("First 5 Rows")
print("="*40)
print(df.head())

print("\n" + "="*40)
print("Last 5 Rows")
print("="*40)
print(df.tail())

#  DATA PREPARATION (RFM CALCULATION)
#Convert Date to Python format
df['Order Date'] = pd.to_datetime(df['Order Date'])
ref_date = df['Order Date'].max() + pd.Timedelta(days=1) #2014-12-31, ref_date = 2015-01-01
print("\n" + "="*40)
print("RFM CALCULATION - R Value")
print("="*40)
print(ref_date)

# Grouping by Customer ID to get RFM values
rfm = df.groupby('Customer ID').agg({
    'Order Date': lambda x: (ref_date - x.max()).days, # Recency: Days since last order                                    def get_days(x):
    'Order ID': 'count',                             # Frequency: Total number of orders                                 latest_date = x.max()    
    'Sales': 'sum'                                   # Monetary: Total money spent                                       diff = ref_date - latest_date    return diff.days
}).rename(columns={
    'Order Date': 'Recency',
    'Order ID': 'Frequency',
    'Sales': 'Monetary'
})
print("\n" + "="*40)
print(" First 5 rows of RFM Table ")
print("="*40)
print(rfm.head())
print("\n" + "="*40)
print(" Last 5 rows of RFM Table ")
print("="*40)
print(df.tail())



# ==========================================
# DATA SCALING
# ==========================================
# KMeans is sensitive to scale, so we normalize the data
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm)
print("\n" + "="*40)
print(" RFM_Scaled ")
print("="*40)
print(rfm_scaled)

# ==========================================
#  K-MEANS CLUSTERING
# ==========================================
#  4 clusters to represent 4 types of customers
kmeans = KMeans(n_clusters=4, init='k-means++', random_state=42, n_init=10)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)
print("\n" + "="*40)
print(" RFM_ K-Means Cluster ")
print("="*40)
print(rfm['Cluster'])

# ==========================================
# LABELLING THE CLUSTERS
# ==========================================
#  Cluster numbers (0,1,2,3)  
# 
def name_clusters(cluster_id):
    if cluster_id == 0: return 'Regular Customers'
    elif cluster_id == 1: return 'Occasional Buyers'
    elif cluster_id == 2: return 'VIP  Customers'
    else: return 'At-Risk / Churned'

rfm['Segment'] = rfm['Cluster'].apply(name_clusters)

print("\n" + "="*40)
print(" RFM_Segment ")
print("="*40)
print(rfm['Segment'])

# ==========================================
#  FINAL SUMMARY REPORT (To Check Labels)
# ==========================================
print("\n" + "="*50)
print("AVERAGE RFM VALUES PER SEGMENT")
print("="*50)

# Mean (Average) calculation
summary = rfm.groupby('Segment')[['Recency', 'Frequency', 'Monetary']].mean()
print(summary)

print("\n" + "="*50)
print("CUSTOMER COUNT PER SEGMENT")
print("="*50)
print(rfm['Segment'].value_counts())

# ======================================================
#  CLEAN SEGMENT NAMES (Fixes Spacing Errors)
# ======================================================
# This line replaces multiple spaces with a single space and trims ends.
# It ensures names like 'VIP  Customers' match 'VIP Customers' in our dictionary.
rfm['Segment'] = rfm['Segment'].str.replace(r'\s+', ' ', regex=True).str.strip()

# ======================================================
#  YELLOW THEME & STYLE SETTINGS
# ======================================================
sns.set_style("whitegrid")

# Defining the color variables
dark_gold = "#B8860B"     # For borders and text
soft_yellow = "#FFFDE7"   # For background
bright_yellow = "#FDD835"  # For grid lines

# Updating global plot parameters for a consistent theme
plt.rcParams.update({
    'axes.facecolor': soft_yellow, 
    'figure.facecolor': soft_yellow,
    'axes.edgecolor': dark_gold,
    'axes.labelcolor': dark_gold,
    'xtick.color': dark_gold, 
    'ytick.color': dark_gold, 
    'text.color': dark_gold,
    'grid.color': bright_yellow,
    'grid.alpha': 0.4
})

# Mapping specific colors to cleaned Segment names
yellow_palette = {
    'VIP Customers': "#FF6F00",      # Deep Amber
    'Regular Customers': "#FFA000",   # Amber
    'Occasional Buyers': "#FFC107",   # Gold
    'At-Risk / Churned': "#FFE082"    # Pale Yellow
}


# ======================================================
#  SCATTER PLOT: FREQUENCY vs MONETARY
# ======================================================
plt.figure(figsize=(7, 5))
sns.scatterplot(
    data=rfm, 
    x='Frequency', 
    y='Monetary', 
    hue='Segment', 
    palette='bright', 
    s=150, 
    edgecolor=dark_gold
)

plt.title('Customer Segmentation Map (Frequency vs Monetary)', fontweight='bold', fontsize=14)
plt.xlabel('Number of Orders (Frequency)')
plt.ylabel('Total Spend (Monetary)')
plt.legend(bbox_to_anchor=(1, 1), loc='upper left')
plt.tight_layout()
plt.show()

# ======================================================
#  BAR CHART: AVERAGE SPENDING PER SEGMENT
# ======================================================
# 1. Re-calculating the mean values
avg_rfm = rfm.groupby('Segment')[['Monetary']].mean().reset_index()
# 2. Define the exact order we want to see
segment_order = ['VIP Customers', 'Regular Customers', 'Occasional Buyers', 'At-Risk / Churned']
plt.figure(figsize=(7, 6))
# 3. Create the bar plot
# We use 'hue' to ensure the palette maps correctly to each bar
ax = sns.barplot(
    data=avg_rfm, 
    x='Segment', 
    y='Monetary', 
    palette=yellow_palette,
    hue='Segment',
    order=segment_order,
    legend=False
)
# 4. ADDING DATA LABELS ON TOP OF EVERY BAR
# We loop through containers to make sure every bar is labeled
for container in ax.containers:
    ax.bar_label(container, padding=3, fontweight='bold')

# 5. Formatting the Chart
plt.title('Average Spending per Customer Segment', fontweight='bold', fontsize=14)
plt.xlabel('Customer Segment', fontweight='bold')
plt.ylabel('Average Sales ($)', fontweight='bold')

# 6. Safety check: Set Y-limit based on the maximum value available
max_val = avg_rfm['Monetary'].max() if not avg_rfm['Monetary'].empty else 100
plt.ylim(0, max_val * 1.2) 

plt.tight_layout()
plt.show()   


# ======================================================
# HISTPLOT (OVERALL DISTRIBUTION OF CUSTOMER BY RECENCY)
# ======================================================
# Shows the distribution of all customers by Recency
plt.figure(figsize=(10, 5))

# We use 'dark_gold' for the KDE line and 'bright_yellow' for the bars
sns.histplot(
    data=rfm, 
    x='Recency', 
    bins=30, 
    kde=True, 
    color="#FFB300",         # Amber/Yellow color for bars
    line_kws={'color': "#B8860B", 'linewidth': 3} # Darker gold for the trend line
)

plt.title('Overall Distribution of Customers by Recency', fontweight='bold', fontsize=15)
plt.xlabel('Days Since Last Purchase', fontweight='bold', fontsize=12)
plt.ylabel('Number of Customers', fontweight='bold', fontsize=12)

# Adding a vertical line for the average recency (Optional but professional)
plt.axvline(rfm['Recency'].mean(), color='#B8860B', linestyle='--', label='Average')

plt.tight_layout()
plt.show()



# ======================================================
# COUNTPLOT: ORIGINAL DATASET SEGMENTS (Yellow Theme)
# ======================================================

# 1. Defining colors for the original categories
original_palette = {
    'Consumer': "#FF6F00",      # Deep Amber
    'Corporate': "#FFA000",     # Amber
    'Home Office': "#FFC107"    # Gold
}

plt.figure(figsize=(10, 6))

# ======================================================
# 1. PIE CHART (Donut Style) - Customer Share
# ======================================================
plt.figure(figsize=(8, 8))
segment_counts = rfm['Segment'].value_counts()

# Using our yellow palette colors
colors = ["#FF6F00", "#FFA000", "#FFC107", "#FFE082"]

plt.pie(segment_counts, labels=segment_counts.index, autopct='%1.1f%%', 
        startangle=140, colors=colors, wedgeprops={'edgecolor': dark_gold, 'linewidth': 2})

# Drawing a circle in the middle to make it a DONUT chart
centre_circle = plt.Circle((0,0), 0.70, fc=soft_yellow)
fig = plt.gcf()
fig.gca().add_artist(centre_circle)

plt.title('Percentage Share of Each Segment', fontweight='bold', fontsize=15)
plt.show()

# ======================================================
# 2. VIOLIN PLOT - Spending Distribution
# ======================================================
plt.figure(figsize=(10, 6))
sns.violinplot(data=rfm, x='Segment', y='Monetary', palette=yellow_palette, hue='Segment', legend=False)

plt.title('Spending Density (Violin Plot)', fontweight='bold', fontsize=14)
plt.ylabel('Monetary ($)')
plt.show()

# ======================================================
# 3. PAIR PLOT - Multi-Relationship
# ======================================================
# This will show many charts at once!
sns.pairplot(rfm[['Recency', 'Frequency', 'Monetary', 'Segment']], 
             hue='Segment', palette=yellow_palette, diag_kind='kde')
plt.suptitle('Multi-Variable Relationship Analysis', y=1.02, fontweight='bold')
plt.show()
