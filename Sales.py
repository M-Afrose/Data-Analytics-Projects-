#Sales Data Analysis & Prediction

#Coffee Sales Data Analysis & Prediction
# ==============================
# 1. Import Libraries
# ==============================
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# ==============================
# 2. Load Dataset
# ==============================
print("\n" + "="*40)
print("COFFEE SALES DATASET")
print("="*40)
df = pd.read_excel("Coffee Sales Dataset.xlsx")

#print(df)
print("First 5 Rows")
print(df.head())
print("Last 5 Rows")
print(df.tail())

# ==============================
# 3. Data Cleaning
# ==============================
print("\n" + "="*40)
print("Drop Duplicates")
print("="*40)
df.drop_duplicates(inplace=True)
print(df.drop_duplicates(inplace=True))
print(df.duplicated().sum())

print("\n" + "="*40)
print("Data Info")
print("="*40)
print(df.info())

print("\n" + "="*40)
print("Statistical Summay")
print("="*40)
print(df.describe())

print("\n" + "="*40)
print("Check Missing Values")
print("="*40)
print(df.isnull().sum())

#print("\n" + "="*40)
#print("Fill Missing Values With Mean")
#print("="*40)
# Calculate mean only for numeric columns, then fill
#df = df.fillna(df.mean(numeric_only=True))
#print(df)


# ==============================
# 4. Create Sales Column
# ==============================
print("\n" + "="*40)
print("Create Sales Column")
print("="*40)
df['Sales'] = df['transaction_qty'] * df['unit_price']
print(df['Sales'])

print("\n_____Sales Cloumn_______")
print(df.head())

# ==============================
# 3. ADVANCED STATS: Outlier Removal (Quantiles)
# ==============================
# Identifying outliers using Interquartile Range (IQR)
Q1 = df['Sales'].quantile(0.25)
Q3 = df['Sales'].quantile(0.75)
IQR = Q3 - Q1
lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR



# ==============================
# 5. Brown Theme Settings
# ==============================
sns.set_style("whitegrid")
brown, light_brown, cream = "#5C4033", "#D2B48C", "#F5F5DC"
plt.rcParams.update({
    'axes.facecolor': cream,
    'figure.facecolor': cream,
    'axes.edgecolor': brown,
    'axes.labelcolor': brown,
    'xtick.color': brown,
    'ytick.color': brown,
    'text.color': brown
})

# ==============================
# 5. VISUALIZATION: Boxplot & Heatmap
# ==============================
# Boxplot for Outlier Visualization
plt.figure(figsize=(8, 4))
sns.boxplot(x=df['Sales'], color=light_brown)
plt.title("Boxplot: Sales Distribution (No Outliers)")
plt.show()

# Heatmap for Correlation
plt.figure(figsize=(8, 6))
numeric_cols = df[['transaction_qty', 'unit_price', 'Sales']]
sns.heatmap(numeric_cols.corr(), annot=True, cmap='YlOrBr')
plt.title("Correlation Heatmap")
plt.show()

# ==============================
# 12. Product Analysis
# ==============================

print("\n" + "="*40)
print("PRODUCT  LOCATION ,CATEGORY, TYPE SUMMARIES")
print("="*40)

# 1. Store Location Summary
print("\n--- Store Location Counts ---")
location_counts = df['store_location'].value_counts().reset_index()
location_counts.columns = ['Location Name', 'Count']
print(location_counts)
# 1. Location Sales
plt.figure(figsize=(10, 7))
location_sales = df.groupby('store_location')['Sales'].sum().sort_values(ascending=False).reset_index()
ax = sns.barplot(data=location_sales, y='store_location', x='Sales', color=brown)
ax.bar_label(ax.containers[0],fmt='$%g', label_type='edge', padding=3)

plt.title("Sales by Location")
plt.show()


# 2. Product Category Summary
print("\n--- Product Category Counts ---")
category_counts = df['product_category'].value_counts().reset_index()
category_counts.columns = ['Category Name', 'Count']
print(category_counts)
# Group data and sum the sales
category_sales = df.groupby('product_category')['Sales'].sum().reset_index()

plt.figure(figsize=(10, 5))
ax = sns.barplot(data=category_sales, y='product_category', x='Sales', color=light_brown)

# fmt='$%g' adds the $ sign and shows the number simply
ax.bar_label(ax.containers[0], fmt='$%g', padding=3) 

plt.title("Sales by Category")
plt.show()



# 3. Product Type Summary
print("\n--- Product Type Counts ---")
type_counts = df['product_type'].value_counts().reset_index()
type_counts.columns = ['Product Type', 'Count']
print(type_counts)
# Group data and sum the sales
type_sales = df.groupby('product_type')['Sales'].sum().reset_index()

plt.figure(figsize=(10, 10))
ax = sns.barplot(data=type_sales, y='product_type', x='Sales', color=brown)

# Using the same simple formatting
ax.bar_label(ax.containers[0], fmt='$%g', padding=3) 

plt.title("Sales by Product Type")
plt.show()



#==============================
# 6. Train Model
# ==============================
X = df[['transaction_qty', 'unit_price']]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()

model.fit(X_train, y_train)

# ==============================
# 7. 3D Regression Plane (Correction Section)
# ==============================
#  Warning varaama irukka DataFrame-ah use pandrom
x_range = np.linspace(df['transaction_qty'].min(), df['transaction_qty'].max(), 30)
y_range = np.linspace(df['unit_price'].min(), df['unit_price'].max(), 30)
x_surf, y_surf = np.meshgrid(x_range, y_range)

# Input features-ah DataFrame-ah mathuna feature name warning varathu
surf_df = pd.DataFrame({
    'transaction_qty': x_surf.ravel(),
    'unit_price': y_surf.ravel()
})

z_surf = model.predict(surf_df).reshape(x_surf.shape)


# ==============================
# 8. Final 3D Visual
# ==============================
fig = plt.figure(figsize=(7, 5))
ax = fig.add_subplot(111, projection='3d')

# Actual Scatter points
ax.scatter(df['transaction_qty'], df['unit_price'], df['Sales'], 
           color=brown, alpha=0.7, label="Actual Sales")

# Regression Plane
ax.plot_surface(x_surf, y_surf, z_surf, color=light_brown, alpha=0.4)

ax.set_xlabel('Quantity', fontweight='bold')
ax.set_ylabel('Price', fontweight='bold')
ax.set_zlabel('Sales ($)', fontweight='bold')
plt.title("3D Regression: Coffee Sales Analysis", fontweight='bold')

ax.legend()
plt.show()

# ==============================
# 9. Predicted Sales Only
# ==============================
# You MUST run this line to define y_pred!
y_pred = model.predict(X_test)

# Calculate metrics (Optional but good to have)
r2 = r2_score(y_test, y_pred)
print(f"R-squared Score: {r2:.2f}")
fig = plt.figure(figsize=(7, 5))
ax = fig.add_subplot(111, projection='3d')

# 1. Plot ONLY the Predicted Points (Red X)
# These are the values your model calculated
ax.scatter(X_test['transaction_qty'], X_test['unit_price'], y_pred, 
           color='red', marker='x', s=60, label="Model Predictions")

# 2. Plot the Regression Plane (The "Logic" Surface)
# This shows the continuous trend the model follows
ax.plot_surface(x_surf, y_surf, z_surf, color=light_brown, alpha=0.3)

# 3. Aesthetics
ax.set_xlabel('Quantity', fontweight='bold')
ax.set_ylabel('Unit Price', fontweight='bold')
ax.set_zlabel('Predicted Sales ($)', fontweight='bold')
plt.title(" Model Predictions: Coffee Sales", fontweight='bold')

# Remove the legend since it's just one data type, or keep it for clarity
ax.legend()

plt.show()


# Model performance check
print("\n" + "="*40)
print("MSE & R2 Score")
print("="*40)
y_pred = model.predict(X_test)
print(f"MSE: {mean_squared_error(y_test, y_pred):.2f}")
print(f"R2 Score: {r2_score(y_test, y_pred):.2f}")


# Sales Data Analysis & Prediction
#CoffeeShop Sales Data Analysis & Prediction

# ==============================
#  Import Libraries
# ==============================
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats #  # Used for statistical analysis (T-Test, Hypothesis Testing)
from scipy.stats import chi2_contingency # Used for Chi-Square Test (check relationship between categories)
from mpl_toolkits.mplot3d import Axes3D ## Used for creating 3D plots (3D graphs)
from sklearn.linear_model import LinearRegression # Machine Learning model for prediction (Sales prediction)
from sklearn.model_selection import train_test_split  # Used to split data into training and testing sets
from sklearn.metrics import mean_squared_error, r2_score ## Used to evaluate model performance (accuracy & error)

# ==============================
#  Load Dataset &  Cleaning
# ==============================
print("\n" + "="*40)
print("LOADING & CLEANING DATA")
print("="*40)
df = pd.read_excel("Coffee Sales Dataset.xlsx")
df.drop_duplicates(inplace=True)

print("\n" + "="*40)
print("Coffee Sales Dataset")
print("="*40)
print(df.head())
print(df.tail())

print("\n" + "="*40)
print("Drop Duplicates")
print("="*40)
df.drop_duplicates(inplace=True)
print(df.drop_duplicates(inplace=True))
print(df.duplicated().sum())

# ==============================
#  BASIC DATA CHECK
# ==============================

print("\n" + "="*40)
print("Data Info")
print("="*40)
print(df.info())

print("\n" + "="*40)
print("Statistical Summay")
print("="*40)
print(df.describe())

print("\n" + "="*40)
print("Check Missing Values")
print("="*40)
print(df.isnull().sum())

#print("\n" + "="*40)
#print("Fill Missing Values With Mean")
#print("="*40)
# Calculate mean only for numeric columns, then fill
#df = df.fillna(df.mean(numeric_only=True))

 #==============================
#  Create Sales Column
# ==============================
print("\n" + "="*40)
print("Create Sales Column")
print("="*40)
df['Sales'] = df['transaction_qty'] * df['unit_price']
print(df['Sales'])

print("\n_____Sales Cloumn_______")
print(df.head())


# ==============================
# Outlier Identification & Removal (Quantiles)
# ==============================
# Identifying outliers using Interquartile Range (IQR)
print("\n[3] Handling Outliers...")
Q1 = df['Sales'].quantile(0.25)
Q3 = df['Sales'].quantile(0.75)
IQR = Q3 - Q1 
lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

# Remove outliers
df = df[(df['Sales'] >= lower_limit) & (df['Sales'] <= upper_limit)]
print(f"Outliers removed using Quantiles. New Shape: {df.shape}")

# ---  Descriptive Statistics ---
print("\n[4] Statistical Summary...")
print(df[['transaction_qty', 'unit_price', 'Sales']].describe()) 

# ==============================
#  Brown Theme Settings
# ==============================
sns.set_style("whitegrid")
brown, light_brown, cream = "#5C4033", "#D2B48C", "#F5F5DC"
plt.rcParams.update({
    'axes.facecolor': cream, 
    'figure.facecolor': cream,
    'axes.edgecolor': brown, #Graph border (outline)
    'axes.labelcolor': brown,
    'xtick.color': brown, 
    'ytick.color': brown, 
    'text.color': brown
})
# ==============================
# Product Analysis
# ==============================
print("\n" + "="*40)
print("PRODUCT  LOCATION ,CATEGORY, TYPE SUMMARIES")
print("="*40)

# 1. Store Location Summary
print("\n--- Store Location Counts ---")
location_counts = df['store_location'].value_counts().reset_index()
location_counts.columns = ['Location Name', 'Count']
print(location_counts)

# 1. Location Sales (Which store earns more money)
plt.figure(figsize=(10, 5))
location_sales = df.groupby('store_location')['Sales'].sum().sort_values(ascending=False).reset_index()
ax = sns.barplot(data=location_sales, y='store_location', x='Sales', color=brown)
ax.bar_label(ax.containers[0],fmt='$%g', label_type='edge', padding=3)
plt.title("Sales by Location")
plt.savefig("Sales by Location")
plt.show(block=False)


# 2. Product Category Summary
print("\n--- Product Category Counts ---")
category_counts = df['product_category'].value_counts().reset_index()
category_counts.columns = ['Category Name', 'Count']
print(category_counts)

#2. Category Sales 
category_sales = df.groupby('product_category')['Sales'].sum().reset_index()
plt.figure(figsize=(10, 5))
ax = sns.barplot(data=category_sales, y='product_category', x='Sales', color=light_brown)
ax.bar_label(ax.containers[0], fmt='$%g', padding=3) 
plt.title("Sales by Category")
plt.savefig("Sales by Category")
plt.show(block=False)


# 3. Product Type Summary
print("\n--- Product Type Counts ---")
type_counts = df['product_type'].value_counts().reset_index()
type_counts.columns = ['Product Type', 'Count']
print(type_counts)

#Product Type Sales 
type_sales = df.groupby('product_type')['Sales'].sum().reset_index()
plt.figure(figsize=(10, 5))
ax = sns.barplot(data=type_sales, y='product_type', x='Sales', color=brown)
# Using the same simple formatting
ax.bar_label(ax.containers[0], fmt='$%g', padding=3) 
plt.title("Sales by Product Type")
plt.savefig("Sales by Product Type")
plt.show(block=False)



# Visualization (Boxplot & Heatmap) ---
# "Seaborn Visualization" & "Correlation"
print("\n[6] Generating Relationship Visuals...")

# Boxplot for Outlier Visualization
plt.figure(figsize=(8, 4))
sns.boxplot(x=df['Sales'], color=light_brown)
plt.title("Boxplot: Sales Distribution")
plt.savefig("Boxplot: Sales Distribution")
plt.show(block=False)


# Heatmap for Correlation
plt.figure(figsize=(8, 6))
numeric_cols = df[['transaction_qty', 'unit_price', 'Sales']]
sns.heatmap(numeric_cols.corr(), annot=True, cmap='YlOrBr')
plt.title("Correlation Heatmap")
plt.savefig("Correlation Heatmap")
plt.show(block=False)


# ==============================
# Hypothesis Testing (T-Test) & Chi2_Contingency( Chi2 )
# ==============================
print("\n" + "="*40)
print("HYPOTHESIS TESTING (T-TEST) & CHI2_CONTINGENCY")
print("="*40)
# Comparing Sales between two locations
loc1 = df[df['store_location'] == 'Lower Manhattan']['Sales']
loc2 = df[df['store_location'] == "Hell's Kitchen"]['Sales']
print(loc1.mean())
print(loc2.mean())
t_stat, p_val = stats.ttest_ind(loc1, loc2)
print(f"P-Value: {p_val:.4f}")
if p_val < 0.05:
    print("Conclusion: Significant difference found between locations (P < 0.05)")
else:
    print("Conclusion: No significant difference found.")    #fail to reject the null hypothesis

    from scipy.stats import chi2_contingency

print("\n--- Business Logic Test (Chi-Square) ---")

#  comparing Location vs Product
# (Example: Does 'Manhattan' sell more 'Coffee' than other places?)
check_table = pd.crosstab(df['store_location'], df['product_category'])
#  (The 'p' is the most important part)
score, p, dof, expected = chi2_contingency(check_table)

print(f"Relationship Score: {score:.2f}")
print(f"P-Value: {p:.4f}")

# Result
if p < 0.05:
    print("Conclusion: Yes, the location affects what people buy!")
else:
    print("Conclusion: No, people buy the same things everywhere.")

# ==============================
#  Train  Model
# ==============================
print("\n[9] Training Prediction Model...")
X = df[['transaction_qty', 'unit_price']]
y = df['Sales']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()  # Machine Learning model for prediction (Sales prediction)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ==============================
#  3D Regression Visuals
# ==============================
# 3D Plane Logic
y_pred = model.predict(X_test)

x_range = np.linspace(df['transaction_qty'].min(), df['transaction_qty'].max(), 30)
y_range = np.linspace(df['unit_price'].min(), df['unit_price'].max(), 30)
x_surf, y_surf = np.meshgrid(x_range, y_range)
surf_df = pd.DataFrame({'transaction_qty': x_surf.ravel(), 'unit_price': y_surf.ravel()})
z_surf = model.predict(surf_df).reshape(x_surf.shape)

# Final 3D Plot
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X_test['transaction_qty'], X_test['unit_price'], y_pred, color='red', marker='x', label="Predicted")
ax.plot_surface(x_surf, y_surf, z_surf, color=light_brown, alpha=0.3)
ax.set_xlabel('Qty')
ax.set_ylabel('Price')
ax.set_zlabel('Sales')
plt.title("3D Sales Prediction Model")
plt.savefig("3D Sales Prediction Model")
plt.show(block=False)


fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X_test['transaction_qty'], X_test['unit_price'], y_test, 
           color=brown, alpha=0.4, marker='o', s=40, label="Actual Sales")
ax.plot_surface(x_surf, y_surf, z_surf, color=light_brown, alpha=0.3)
ax.set_xlabel('Qty')
ax.set_ylabel('Price')
ax.set_zlabel('Sales')
plt.title("3D Sales Actual Model")
plt.savefig("3D Sales Actual Model")
plt.show()




# ==============================================================
# FINAL 3D VISUAL: ACTUAL VS PREDICTED
# ==============================================================

# 1. Create the "Predicted" values
y_pred = model.predict(X_test)

# 2. Setup the "Logic Surface" (The background plane)
x_range = np.linspace(df['transaction_qty'].min(), df['transaction_qty'].max(), 30)
y_range = np.linspace(df['unit_price'].min(), df['unit_price'].max(), 30)
x_surf, y_surf = np.meshgrid(x_range, y_range)
surf_df = pd.DataFrame({'transaction_qty': x_surf.ravel(), 'unit_price': y_surf.ravel()})
z_surf = model.predict(surf_df).reshape(x_surf.shape)

# 3. Create the Plot
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# --- Plot 1: Actual Sales (Brown Circles) ---
ax.scatter(X_test['transaction_qty'], X_test['unit_price'], y_test, 
           color=brown, alpha=0.4, marker='o', s=40, label="Actual Sales")

# --- Plot 2: Model Predictions (Red X) ---
ax.scatter(X_test['transaction_qty'], X_test['unit_price'], y_pred, 
           color='red', marker='x', s=60, label="Model Prediction")

# --- Plot 3: The Regression Plane (Background) ---
ax.plot_surface(x_surf, y_surf, z_surf, color=light_brown, alpha=0.2)

# --- Labels & Title ---
ax.set_xlabel('Quantity')
ax.set_ylabel('Price')
ax.set_zlabel('Sales ($)')
plt.title("Actual vs Predicted Sales: 3D View")
ax.legend()
plt.savefig("Actual vs Predicted Sales: 3D View")
plt.show()




# --- The Math Behind the Prediction ---
print("\n--- Model Logic (Simple Formula) ---")

intercept = model.intercept_
coef_qty = model.coef_[0]
coef_price = model.coef_[1]

print(f"1. Base Value (Intercept): ${intercept:.2f}")
print(f"2. For every 1 cup sold, Sales increases by: ${coef_qty:.2f}")
print(f"3. For every $1 price increase, Sales increases by: ${coef_price:.2f}")

print(f"\nFinal Formula: Sales = ({coef_qty:.2f} * Qty) + ({coef_price:.2f} * Price) + {intercept:.2f}")

# Final Metrics
print("\n" + "="*40)
print("MODEL PERFORMANCE")
print("="*40)
print(f"R2 Score: {r2_score(y_test, y_pred):.2f}")
print(f"Mean Squared Error: {mean_squared_error(y_test, y_pred):.2f}")
































# 1. Create a unique list of Store, Category, and Product Type
#menu = df.groupby(['store_location', 'product_category', 'product_type']).size().reset_index()

# 2. Print the menu as a clean list for reference
for loc in menu['store_location'].unique():
    print(f"\n {loc}:")
    print(menu[menu['store_location'] == loc][['product_category', 'product_type']].to_string(index=False))



# --- STEP 11: Flexible Query Function (Advanced Slicer) ---
def check_my_sales(loc=None, cat=None, typ=None):
    """
    Acts as a dynamic slicer. If you leave a field empty, 
    it includes all data for that field.
    """
    query_df = df.copy()
    
    # Apply filters only if the user provides a value
    if loc:
        query_df = query_df[query_df['store_location'] == loc]
    if cat:
        query_df = query_df[query_df['product_category'] == cat]
    if typ:
        query_df = query_df[query_df['product_type'] == typ]
        
    # Check if data exists
    if query_df.empty:
        print("No data found for this selection.")
    else:
        total = query_df['Sales'].sum()
        print("-" * 30)
        print(f"REPORT SUMMARY")
        print(f"Location: {loc if loc else 'All'}")
        print(f"Category: {cat if cat else 'All'}")
        print(f"Type    : {typ if typ else 'All'}")
        print(f"TOTAL SALES: ${total:,.2f}")
        print("-" * 30)


# 1. Search by Location only
#check_my_sales(loc="Astoria")

# 2. Search by Location and Category
#check_my_sales(loc="Hell's Kitchen", cat="Bakery")

# 3. Search by all three (Specific Drill-down)
#check_my_sales("Astoria", "Bakery", "Biscotti")

# --- STEP 11: Final Integrated Slicer (Text + Visual Show Only) ---
def check_my_sales(loc=None, cat=None, typ=None):
    # 1. Start with a copy to protect original data
    res = df.copy()
    
    # 2. Sequential filtering
    if loc: res = res[res['store_location'] == loc]
    if cat: res = res[res['product_category'] == cat]
    if typ: res = res[res['product_type'] == typ]

    # 3. Check if empty and print report
    if res.empty:
        print(" No data found for this selection.")
        return

    total = res['Sales'].sum()
    print("-" * 30)
    print("REPORT SUMMARY")
    print(f"Location: {loc or 'All'}")
    print(f"Category: {cat or 'All'}")
    print(f"Type    : {typ or 'All'}")
    print(f"TOTAL SALES: ${total:,.2f}")
    print("-" * 30)

    # 4. Generate the Chart with Amount Labels
    plt.figure(figsize=(10, 6))
    # Capture the axis (ax) to add labels
    ax = res.groupby('product_type')['Sales'].sum().sort_values().plot(kind='barh', color="#5C4033")
    
    # Adding the Amount next to each bar
    ax.bar_label(ax.containers[0], fmt='$%.2f', padding=5)
    
    plt.title(f"Sales Analysis: {loc or 'All'}")
    plt.xlabel("Total Revenue ($)")
    
    # Extra space on the right for the numbers
    plt.xlim(right=res.groupby('product_type')['Sales'].sum().max() * 1.3)
    
    plt.tight_layout()
    plt.show(block=False)

# --- HOW TO TEST IT ---
check_my_sales(loc="Lower Manhattan", cat="Packaged Chocolate", typ="Drinking Chocolate")
# 3. Search by all three (Specific Drill-down)






