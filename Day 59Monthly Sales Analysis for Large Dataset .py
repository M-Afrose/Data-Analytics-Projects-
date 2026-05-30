
import pandas as pd

# =====================================================================
#  Automatically Create Dummy Dataset (Since no local file exists)
# =====================================================================
dummy_data = """Region,Sales,Quantity
North,1500.50,12
South,2300.25,15
East,850.00,5
West,3100.75,22
North,420.10,3
South,1250.00,8
East,2900.40,18
West,1750.90,11
North,980.25,6
South,3400.00,25
East,1150.50,7
West,2100.30,14
North,630.00,4
South,1850.80,10
East,2700.20,19
West,1350.60,9
North,3150.45,21
South,920.15,5
East,2250.00,13
West,1600.35,11"""

# Saving the data as "large_sales.csv"
with open("large_sales.csv", "w") as f:
    f.write(dummy_data.strip())

print(" 'large_sales.csv' has been successfully created\n")

# =====================================================================
# View Data in Terminal
# =====================================================================
print("--- [Terminal View] Displaying Dataset ---")

# CSV file
df = pd.read_csv("large_sales.csv")

print("\n" + "="*40)
print("Data")
print("="*40)
print(df)

# =====================================================================
#  Load Data in Chunks & Calculate Total Sales
# =====================================================================
print("--- [Pandas] Processing Chunks (Steps 1-6) ---")
chunk_size = 5  #  Small chunk size used for testing this small dataset
total_sales = 0

#  Start chunk loop
for chunk in pd.read_csv("large_sales.csv", chunksize=chunk_size): 
    #  Aggregate Total Sales
    total_sales += chunk['Sales'].sum()

#  Print Final Total
print("\n" + "="*40)
print("Total Sales")
print("="*40)
print(total_sales)

# =====================================================================
#  Optimize Data Types
# =====================================================================
print("\n--- [Optimization] Downcasting Memory (Steps 7-10) ---")
print("Before Optimization dtypes:")
sample_chunk = next(pd.read_csv("large_sales.csv", chunksize=chunk_size))
print(sample_chunk.dtypes)

# Loop to optimize data types
for chunk in pd.read_csv("large_sales.csv", chunksize=chunk_size):         
    chunk['Sales'] = chunk['Sales'].astype('float32')    # Step 9
    chunk['Quantity'] = chunk['Quantity'].astype('int32') # Step 10

print("\nAfter Optimization dtypes:")
print(chunk.dtypes) 
print("-" * 40)

# =====================================================================
#  Use Dask for Aggregation (With Safe Python 3.14 Fallback)
# =====================================================================
print("\n--- [Dask/Pandas] GroupBy Aggregation  ---")
try:
    # Importing inside the try block so it won't crash the whole file on Python 3.14
    import dask.dataframe as dd
    
    # Step 13: Read CSV using Dask
    df = dd.read_csv("large_sales.csv") 

    # Step 14 & 15: GroupBy Region and compute final result
    result = df.groupby('Region')['Sales'].sum().compute() 
    print(result)
    print("\n Outcome: All steps completed successfully using Dask")

except Exception as e:
    print(" Dask is not yet compatible with your Python 3.14 environment")
    print(" Switching to Memory-Safe Pandas Chunk-Aggregation fallback\n")
    
    # Smart Fallback: Memory-safe chunk-by-chunk GroupBy aggregation using Pandas
    pandas_groupby = pd.Series(dtype='float32')
    for chunk in pd.read_csv("large_sales.csv", chunksize=chunk_size):
        chunk_summary = chunk.groupby('Region')['Sales'].sum()
        pandas_groupby = pandas_groupby.add(chunk_summary, fill_value=0)
        
    print(pandas_groupby)
    print("\n Outcome: All aggregates calculated successfully using optimized Pandas chunks")
