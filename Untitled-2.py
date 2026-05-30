# ==============================================================================
# STEP 1: DATA INGESTION (EXCEL) & DYNAMIC COLUMN MATCHING
# ==============================================================================
print(" Loading Excel dataset and correcting date formats...")

# Read the excel file
df = pd.read_excel('Datacosupply Chain.xlsx')
col_map = {}
for col in df.columns:
    clean_col = str(col).strip().lower().replace(" ", "").replace("_", "")
    
    if clean_col == 'orderid':
        col_map[col] = 'Order_Id'
    elif clean_col == 'type':
        col_map[col] = 'Payment_Type'
    elif clean_col in ['daysforshipping(real)', 'daysforshippingreal']:
        col_map[col] = 'Actual_Days'
    elif clean_col in ['daysforshipment(scheduled)', 'daysforshipmentscheduled']:
        col_map[col] = 'Scheduled_Days'
    elif clean_col in ['orderitemdiscountrate', 'discountrate']:
        col_map[col] = 'Discount_Rate'
    elif clean_col in ['orderprofitperorder', 'orderprofit']:
        col_map[col] = 'Order_Profit'
    elif clean_col in ['ordercountry', 'country']:
        col_map[col] = 'Country'
    elif clean_col == 'orderdate':
        col_map[col] = 'Order_Date'
    elif clean_col == 'shippingdate':
        col_map[col] = 'Shipping_Date'

# Apply the smart renaming map
df = df.rename(columns=col_map)
print(df.head())
print(df.tail())

# Fallback column creation if something is still completely missing in Excel
required_cols = ['Order_Id', 'Payment_Type', 'Actual_Days', 'Scheduled_Days', 'Discount_Rate', 'Order_Profit', 'Country', 'Order_Date', 'Shipping_Date']
for rc in required_cols:
    if rc not in df.columns:
        # If column name mismatch happens, creating fallback safe dummy or mapping existing index
        if rc == 'Order_Date':
            # Auto-detecting column that contains date string as fallback
            date_cols = [c for c in df.columns if 'date' in str(c).lower()]
            if date_cols: df = df.rename(columns={date_cols[0]: 'Order_Date'})
            else: df['Order_Date'] = pd.Timestamp.now()
        else:
            df[rc] = 0






            # Plot 1: Funnel Analysis Chart
fig, ax = plt.subplots(figsize=(10, 6))
custom_funnel_colors = [BROWN, GOLDEN_YELLOW, ACCENT_ORANGE, ACCENT_GOLD]
bars = ax.barh(funnel_data['Stage'], funnel_data['Count'], color=custom_funnel_colors)
ax.set_xlabel('Count', color=BROWN)
ax.set_title('Marketing Funnel Conversion Layers', fontsize=14, fontweight='bold', color=BROWN)
ax.tick_params(colors=BROWN)

for bar, count in zip(bars, funnel_data['Count']):
    ax.text(bar.get_width() + 100, bar.get_y() + bar.get_height()/2, 
            f'{int(count):,}', va='center', fontweight='bold', color=BROWN)

plt.tight_layout()
plt.savefig('funnel_analysis.png', dpi=150)
plt.show()
