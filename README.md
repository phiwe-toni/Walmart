# Walmart

#importing libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns  # For advanced plots
from sklearn.linear_model import LinearRegression  # For demand forecasting
from sklearn.metrics import mean_absolute_error, r2_score  # For model evaluation
 # Loading dataset
df = pd.read_csv('Walmart_Store_Sales.csv')
# Display basic information
df.info()
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 6435 entries, 0 to 6434
Data columns (total 8 columns):
 #   Column        Non-Null Count  Dtype  
---  ------        --------------  -----  
 0   Store         6435 non-null   int64  
 1   Date          6435 non-null   object 
 2   Weekly_Sales  6435 non-null   float64
 3   Holiday_Flag  6435 non-null   int64  
 4   Temperature   6435 non-null   float64
 5   Fuel_Price    6435 non-null   float64
 6   CPI           6435 non-null   float64
 7   Unemployment  6435 non-null   float64
dtypes: float64(5), int64(2), object(1)
memory usage: 402.3+ KB
df.describe
<bound method NDFrame.describe of       Store        Date  Weekly_Sales  Holiday_Flag  Temperature  Fuel_Price  \
0         1  05-02-2010    1643690.90             0        42.31       2.572   
1         1  12-02-2010    1641957.44             1        38.51       2.548   
2         1  19-02-2010    1611968.17             0        39.93       2.514   
3         1  26-02-2010    1409727.59             0        46.63       2.561   
4         1  05-03-2010    1554806.68             0        46.50       2.625   
...     ...         ...           ...           ...          ...         ...   
6430     45  28-09-2012     713173.95             0        64.88       3.997   
6431     45  05-10-2012     733455.07             0        64.89       3.985   
6432     45  12-10-2012     734464.36             0        54.47       4.000   
6433     45  19-10-2012     718125.53             0        56.47       3.969   
6434     45  26-10-2012     760281.43             0        58.85       3.882   

             CPI  Unemployment  
0     211.096358         8.106  
1     211.242170         8.106  
2     211.289143         8.106  
3     211.319643         8.106  
4     211.350143         8.106  
...          ...           ...  
6430  192.013558         8.684  
6431  192.170412         8.667  
6432  192.327265         8.667  
6433  192.330854         8.667  
6434  192.308899         8.667  

[6435 rows x 8 columns]>
df.tail
<bound method NDFrame.tail of       Store        Date  Weekly_Sales  Holiday_Flag  Temperature  Fuel_Price  \
0         1  05-02-2010    1643690.90             0        42.31       2.572   
1         1  12-02-2010    1641957.44             1        38.51       2.548   
2         1  19-02-2010    1611968.17             0        39.93       2.514   
3         1  26-02-2010    1409727.59             0        46.63       2.561   
4         1  05-03-2010    1554806.68             0        46.50       2.625   
...     ...         ...           ...           ...          ...         ...   
6430     45  28-09-2012     713173.95             0        64.88       3.997   
6431     45  05-10-2012     733455.07             0        64.89       3.985   
6432     45  12-10-2012     734464.36             0        54.47       4.000   
6433     45  19-10-2012     718125.53             0        56.47       3.969   
6434     45  26-10-2012     760281.43             0        58.85       3.882   

             CPI  Unemployment  
0     211.096358         8.106  
1     211.242170         8.106  
2     211.289143         8.106  
3     211.319643         8.106  
4     211.350143         8.106  
...          ...           ...  
6430  192.013558         8.684  
6431  192.170412         8.667  
6432  192.327265         8.667  
6433  192.330854         8.667  
6434  192.308899         8.667  

[6435 rows x 8 columns]>
df.head()
Store	Date	Weekly_Sales	Holiday_Flag	Temperature	Fuel_Price	CPI	Unemployment
0	1	05-02-2010	1643690.90	0	42.31	2.572	211.096358	8.106
1	1	12-02-2010	1641957.44	1	38.51	2.548	211.242170	8.106
2	1	19-02-2010	1611968.17	0	39.93	2.514	211.289143	8.106
3	1	26-02-2010	1409727.59	0	46.63	2.561	211.319643	8.106
4	1	05-03-2010	1554806.68	0	46.50	2.625	211.350143	8.106
df.shape
(6435, 8)
#Store with Maximum Standard Deviation + Coefficient of Variation
# Mean, Std Dev, and CV per store
store_stats = df.groupby('Store')['Weekly_Sales'].agg(['mean', 'std']).reset_index()
store_stats['CV'] = store_stats['std'] / store_stats['mean']

# Store with highest standard deviation
max_std_store = store_stats.loc[store_stats['std'].idxmax()]
max_std_store
Store    1.400000e+01
mean     2.020978e+06
std      3.175699e+05
CV       1.571367e-01
Name: 13, dtype: float64
try:
    # Specify the correct date format - 'DD-MM-YYYY'
    df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')
except Exception as e:
    print(f"Error with specified format: {e}")
    # Alternative approach if the above fails
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

# Create Year_Quarter column
df['Year_Quarter'] = df['Date'].dt.to_period('Q')

# Calculate quarterly sales for Q2 and Q3 2012
q2_sales = df[df['Year_Quarter'] == '2012Q2'].groupby('Store')['Weekly_Sales'].sum()
q3_sales = df[df['Year_Quarter'] == '2012Q3'].groupby('Store')['Weekly_Sales'].sum()

# Make sure we have data for both quarters
common_stores = q2_sales.index.intersection(q3_sales.index)
if len(common_stores) == 0:
    print("No stores found with data in both Q2 and Q3 2012")
else:
    # Calculate growth rates for stores present in both quarters
    q2_sales = q2_sales.loc[common_stores]
    q3_sales = q3_sales.loc[common_stores]
   
    growth_rate = ((q3_sales - q2_sales) / q2_sales) * 100
   
    # Find store with highest growth
    best_growth_store = growth_rate.idxmax()
    best_growth_value = growth_rate.max()
   
    print(f"Store {best_growth_store} had the highest quarterly growth rate in Q3 2012: {best_growth_value:.2f}%")
   
    # Identify positive and negative growth stores
    positive_growth = growth_rate[growth_rate > 0]
    negative_growth = growth_rate[growth_rate < 0]
   
    print(f"Number of stores with positive growth: {len(positive_growth)}")
    print(f"Number of stores with negative growth: {len(negative_growth)}")
Store 7 had the highest quarterly growth rate in Q3 2012: 13.33%
Number of stores with positive growth: 10
Number of stores with negative growth: 35
# Total sales by store
max_sales_store = df.groupby('Store')['Weekly_Sales'].sum().reset_index()
max_sales_store.sort_values(by='Weekly_Sales', ascending=False).head(2)
Store	Weekly_Sales
19	20	3.013978e+08
3	4	2.995440e+08
#Holiday vs. Non-Holiday Sales Analysis
# Mean sales during non-holiday weeks
holiday_mean_sales = df[df['Holiday_Flag'] == 1]['Weekly_Sales'].mean()
non_holiday_mean_sales = df[df['Holiday_Flag'] == 0]['Weekly_Sales'].mean()

higher_sales_holidays = holiday_mean_sales > non_holiday_mean_sales

# List of known holiday dates
holiday_dates = pd.to_datetime([
    '2010-02-12', '2011-02-11', '2012-02-10', '2013-02-08',  # Super Bowl
    '2010-09-10', '2011-09-09', '2012-09-07', '2013-09-06',  # Labour Day
    '2010-11-26', '2011-11-25', '2012-11-23', '2013-11-29',  # Thanksgiving
    '2010-12-31', '2011-12-30', '2012-12-28', '2013-12-27'   # Christmas
])

print(f"average holiday sales : {holiday_mean_sales}")
print(f"average non holiday sales: {non_holiday_mean_sales}")
# Filter for holiday dates
holiday_sales = df[df['Date'].isin(holiday_dates)]

# Group and compare

#holiday_mean_sales = holiday_sales.groupby('Date')['Weekly_Sales'].mean().reset_index()
#higher_sales_holidays = holiday_mean_sales[holiday_mean_sales['Weekly_Sales'] > non_holiday_mean_sales]

if higher_sales_holidays:
    print("Holiday weeks have higher sales than non-holiday weeks")
else:
    print("Holiday weeks have lower sales than non-holiday weeks")
average holiday sales : 1122887.8923555557
average non holiday sales: 1041256.3802088555
Holiday weeks have higher sales than non-holiday weeks
df['YearMonth'] = df['Date'].dt.to_period('M')
df['YearSemester'] = df['Date'].apply(lambda x: f"{x.year}-H1" if x.month <= 6 else f"{x.year}-H2")

monthly_sales = df.groupby('YearMonth')['Weekly_Sales'].sum()
semester_sales = df.groupby('YearSemester')['Weekly_Sales'].sum()

plt.figure(figsize=(10, 5))
monthly_sales.plot(title="Monthly Sales Trends", marker='o')
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.grid()
plt.show()

print("Semester-wise total sales:\n", semester_sales)

Semester-wise total sales:
 YearSemester
2010-H1    9.826223e+08
2010-H2    1.306264e+09
2011-H1    1.127340e+09
2011-H2    1.320860e+09
2012-H1    1.210765e+09
2012-H2    7.893674e+08
Name: Weekly_Sales, dtype: float64
store_1 = df[df['Store'] == 1].copy()
store_1['Days_since_start'] = (store_1['Date'] - store_1['Date'].min()).dt.days

X = store_1[['Days_since_start', 'Fuel_Price', 'CPI', 'Unemployment']]
y = store_1['Weekly_Sales']

model = LinearRegression()
model.fit(X, y)

y_pred = model.predict(X)
accuracy = r2_score(y, y_pred)

print(f"Linear Regression Model Accuracy: {accuracy:.4f}")
Linear Regression Model Accuracy: 0.0852
