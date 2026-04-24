# -*- coding: utf-8 -*-
"""
Created on Sat Apr 11 19:36:36 2026

@author: DELL
"""

#Import the Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

#Import the datasets
crops = pd.read_csv("C:/Users/DELL/Desktop/Spyder files/Project/dataset_crops_production_in_india.csv")
rainfall = pd.read_csv("C:/Users/DELL/Desktop/Spyder files/Project/sub-division_rainfall_act_dep_1901-2015.csv")

#Getting information and Description aout the datasets
#1.crops dataset
print(crops.info())
print(crops.describe())

#2.rainfall dataset
print(rainfall.info())
print(rainfall.describe())


#Cleaning the datasets

#1. Standarlise the null values of datasets to null
crops.replace(['NA','Na','NULL',''],np.nan,inplace = True)
rainfall.replace(['NA','Na','NULL',''],np.nan,inplace = True)

#2.Checking NAN values
print(crops.isnull().sum())
print(rainfall.isnull().sum())

#Handling the NANs
#if production is empty then it means no production was there 
crops.rename(columns={"Crop_Year": "YEAR"}, inplace=True)
crops['Production'].fillna(0,inplace = True)

#in another dataset
null_values = ['JAN','FEB','MAR','APR','MAY','JUN','JUL','AUG','SEP','OCT','NOV','DEC','ANNUAL','JF','MAM','JJAS','OND']
for col in null_values:
    rainfall[col].fillna(rainfall[col].mean(), inplace = True)
    
#Checking nan again
print(crops.isnull().sum())
print(rainfall.isnull().sum())

#Dropping rows which interept
print(rainfall["YEAR"].dtype)
rainfall["YEAR"] = pd.to_numeric(rainfall["YEAR"], errors='coerce')
rainfall = rainfall[rainfall["YEAR"] >= 1997]

#Mapping the SubDivision of rainfall dataset to State names of crops dataset
#1.Check Unique Values
print(rainfall['SUBDIVISION'].unique())
print(crops['State_Name'].unique())

#2.Mapping the subdivision and states with the original_states
subdivision_to_state = {
    "ANDAMAN & NICOBAR ISLANDS": "Andaman and Nicobar Islands",
    "ARUNACHAL PRADESH": "Arunachal Pradesh",
    "ASSAM & MEGHALAYA": "Assam",
    "BIHAR": "Bihar",
    "CHHATTISGARH": "Chhattisgarh",
    "COASTAL ANDHRA PRADESH": "Andhra Pradesh",
    "COASTAL KARNATAKA": "Karnataka",
    "EAST MADHYA PRADESH": "Madhya Pradesh",
    "EAST RAJASTHAN": "Rajasthan",
    "EAST UTTAR PRADESH": "Uttar Pradesh",
    "GANGETIC WEST BENGAL": "West Bengal",
    "GUJARAT REGION": "Gujarat",
    "HARYANA DELHI & CHANDIGARH": "Haryana",
    "HIMACHAL PRADESH": "Himachal Pradesh",
    "JAMMU & KASHMIR": "Jammu and Kashmir",
    "JHARKHAND": "Jharkhand",
    "KERALA": "Kerala",
    "KONKAN & GOA": "Goa",
    "LAKSHADWEEP": "Kerala",
    "MADHYA MAHARASHTRA": "Maharashtra",
    "MATATHWADA": "Maharashtra",
    "NAGA MANI MIZO TRIPURA": "Seven Sisters",
    "NORTH INTERIOR KARNATAKA": "Karnataka",
    "ORISSA": "Odisha",
    "PUNJAB": "Punjab",
    "RAYALSEEMA": "Andhra Pradesh",
    "SAURASHTRA & KUTCH": "Gujarat",
    "SOUTH INTERIOR KARNATAKA": "Karnataka",
    "SUB HIMALAYAN WEST BENGAL & SIKKIM": "West Bengal",
    "TAMIL NADU": "Tamil Nadu",
    "TELANGANA": "Telangana",
    "UTTARAKHAND": "Uttarakhand",
    "VIDARBHA": "Maharashtra",
    "WEST MADHYA PRADESH": "Madhya Pradesh",
    "WEST RAJASTHAN": "Rajasthan",
    "WEST UTTAR PRADESH": "Uttar Pradesh"
}

rainfall["STATE"] = rainfall["SUBDIVISION"].map(subdivision_to_state)

state_to_original = {
    "Andaman and Nicobar Islands": "Andaman and Nicobar Islands",
    "Andhra Pradesh": "Andhra Pradesh",
    "Arunachal Pradesh": "Arunachal Pradesh",
    "Assam": "Assam",
    "Bihar": "Bihar",
    "Chandigarh": "Punjab",
    "Chhattisgarh": "Chhattisgarh",
    "Dadra and Nagar Haveli": "Gujarat",
    "Goa": "Goa",
    "Gujarat": "Gujarat",
    "Haryana": "Haryana",
    "Himachal Pradesh": "Himachal Pradesh",
    "Jammu and Kashmir": "Jammu and Kashmir",
    "Jharkhand": "Jharkhand",
    "Karnataka": "Karnataka",
    "Kerala": "Kerala",
    "Madhya Pradesh": "Madhya Pradesh",
    "Maharashtra": "Maharashtra",
    "Manipur": "Seven Sisters",
    "Meghalaya": "Seven Sisters",
    "Mizoram": "Seven Sisters",
    "Nagaland": "Seven Sisters",
    "Odisha": "Odisha",
    "Puducherry": "Tamil Nadu",
    "Punjab": "Punjab",
    "Rajasthan": "Rajasthan",
    "Sikkim": "Seven Sisters",
    "Tamil Nadu": "Tamil Nadu",
    "Telangana": "Telangana",
    "Tripura": "Seven Sisters",
    "Uttar Pradesh": "Uttar Pradesh",
    "Uttarakhand": "Uttarakhand",
    "West Bengal": "West Bengal"
}

crops["STATE"] = crops["State_Name"].map(state_to_original)

print(crops.info())
print(rainfall.info())

#Merging the two datasets
merged = pd.merge(crops,rainfall,on=["STATE", "YEAR"], how="inner")

print(merged.info())
print(merged.isnull().sum())

#EDA(Exploratory Data Analysis)

df = merged.copy()

# Feature Engineering
df['Total_Rainfall'] = df['ANNUAL']
df['Yield'] = df['Production'] / df['Area'].replace(0, np.nan)

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (8,5)

#Objective 1: Analyse Rainfall Trend

#-> Year-wise rainfall
rain_year = df.groupby('YEAR')['Total_Rainfall'].mean()

plt.figure()
rain_year.plot(color='blue', linewidth=2)
plt.title("Year-wise Rainfall Trend", fontsize=14)
plt.xlabel("Year")
plt.ylabel("Rainfall")
plt.grid(True)
plt.savefig('fig1.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nInsights:\n Rainfall shows fluctuations over the years with no consistent increasing or decreasing trend, indicating climate variability.")

#-> Region-wise rainfall
rain_region = df.groupby('SUBDIVISION')['Total_Rainfall'].mean().sort_values(ascending=False)

plt.figure(figsize=(10,5))
rain_region.head(10).plot(kind='bar', color='skyblue')
plt.title("Top Rainfall Regions", fontsize=14)
plt.xticks(rotation=45)
plt.savefig('fig1.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nInsights:\n Certain regions consistently receive higher rainfall compared to others, highlighting strong regional disparities in rainfall distribution.")

#-> Seasonal rainfall
season_rain = df.groupby('Season')['Total_Rainfall'].mean()

plt.figure()
season_rain.plot(kind='bar', color=['orange','green','blue','purple'])
plt.title("Seasonal Rainfall Distribution", fontsize=14)
plt.savefig('fig1.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nInsights:\n Rainfall is highest during the monsoon season (Kharif period), confirming that Indian agriculture is largely monsoon-dependent.")

#Objective 2. Evaluate Crop Production Patterns

#-> Year-wise production
prod_year = df.groupby('YEAR')['Production'].sum()

plt.figure()
prod_year.plot(color='green', linewidth=2)
plt.title("Year-wise Crop Production", fontsize=14)
plt.savefig('fig1.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nInsights:\n Crop production varies across years, showing periods of growth and decline, which may be influenced by rainfall and other factors.")

#->State-wise production
state_prod = df.groupby('State_Name')['Production'].sum().sort_values(ascending=False)

plt.figure(figsize=(10,5))
state_prod.head(10).plot(kind='bar', color='teal')
plt.title("Top Producing States", fontsize=14)
plt.xticks(rotation=45)
plt.savefig('fig1.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nInsights:\n A few states contribute significantly to total production, indicating unequal agricultural productivity across regions")

#->Crop-wise production

crop_prod = df.groupby('Crop')['Production'].sum().sort_values(ascending=False)

plt.figure(figsize=(10,5))
crop_prod.head(10).plot(kind='bar', color='brown')
plt.title("Top Crops", fontsize=14)
plt.xticks(rotation=45)
plt.savefig('fig1.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nInsights:\n Certain crops dominate production, suggesting their importance in India’s agricultural economy.")

#Objective 3.Rainfall vs Crop Production
plt.figure()
sns.scatterplot(x=df['Total_Rainfall'], y=df['Production'], color='red')
plt.title("Rainfall vs Production", fontsize=14)
plt.savefig('fig1.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nInsights:\n There is a general positive relationship between rainfall and production, but the scattered pattern suggests other factors also influence output.")

#Objective 4.Identify Rainfall-Dependent Crops
crop_rain = df.groupby('Crop')[['Total_Rainfall','Production']].corr().unstack().iloc[:,1]

crop_rain = crop_rain.sort_values(ascending=False)

print(crop_rain.head(10))   # Highly dependent
print(crop_rain.tail(10))   # Less dependent

print("\nInsights:\n Some crops show strong dependence on rainfall, while others are less affected, indicating differences in irrigation and crop characteristics.")

#Objective 5.Drought & High Rainfall Impact
#Create rainfall categories
df['Rainfall_Category'] = pd.qcut(df['Total_Rainfall'], q=3, labels=['Low','Medium','High'])

#Compare production
impact = df.groupby('Rainfall_Category')['Production'].mean()

plt.figure()
impact.plot(kind='bar', color=['red','yellow','green'])
plt.title("Impact of Rainfall on Production", fontsize=14)
plt.savefig('fig1.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nInsights:\n Low rainfall reduces production, while moderate rainfall supports higher output; excessive rainfall does not always lead to increased production.")

#Objective 6.State-wise Comparative Analysis
state_analysis = df.groupby('State_Name').agg({
    'Total_Rainfall': 'mean',
    'Production': 'sum',
    'Yield': 'mean'
}).sort_values(by='Production', ascending=False)

plt.figure(figsize=(10,5))
state_analysis.head(10)['Production'].plot(kind='bar', color='purple')
plt.title("State-wise Production Comparison", fontsize=14)
plt.xticks(rotation=45)
plt.savefig('fig1.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nInsights:\n Some states achieve high production despite moderate rainfall, suggesting better irrigation and agricultural practices.")

#Objective 7.Correlation Analysis

corr = df[['Total_Rainfall','Production','Area','Yield']].corr()

plt.figure()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Matrix", fontsize=14)
plt.savefig('fig1.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nInsights:\n Area shows a strong correlation with production, while rainfall has a moderate relationship, indicating multiple factors influence agricultural output.")

#Linear Regression Model
# Feature Engineering
df['Total_Rainfall'] = df['ANNUAL']
df['Yield'] = df['Production'] / df['Area']

#Handling Outliers
Q1 = df['Production'].quantile(0.25)
Q3 = df['Production'].quantile(0.75)
IQR = Q3 - Q1
df = df[(df['Production'] >= Q1 - 1.5 * IQR) & 
        (df['Production'] <= Q3 + 1.5 * IQR)]

# Using seasonal rainfall (better than annual)
X = df[['Area', 'JF', 'MAM', 'JJAS', 'OND']]

# Target (log transform for better accuracy)
y = np.log1p(df['Production'])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#Linear Regression model
lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

y_test_actual = np.expm1(y_test)
y_pred_lr_actual = np.expm1(y_pred_lr)

sorted_idx = np.argsort(y_test_actual)

plt.figure()
plt.plot(y_test_actual[sorted_idx], label="Actual", color='blue')
plt.plot(y_pred_lr_actual[sorted_idx], label="Predicted", color='red')
plt.legend()
plt.title("Linear Regression: Actual vs Predicted")
plt.xlabel("Samples")
plt.ylabel("Production")
plt.show()

print("Linear Regression R2:", r2_score(y_test_actual, y_pred_lr_actual))
print("Linear Regression RMSE:", np.sqrt(mean_squared_error(y_test_actual, y_pred_lr_actual)))

#Random Forest Regression
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

y_test_actual = np.expm1(y_test)
y_pred_actual = np.expm1(y_pred)

r2 = r2_score(y_test_actual, y_pred_actual)
rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))

print("R2 Score:", r2)
print("RMSE:", rmse)

residuals = y_test_actual - y_pred_actual

plt.figure()
plt.scatter(y_pred_actual, residuals, color='purple')
plt.axhline(y=0, color='black')
plt.xlabel("Predicted")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.savefig('fig1.png', dpi=150, bbox_inches='tight')
plt.show()

importance = pd.Series(model.feature_importances_, index=['Area','JF','MAM','JJAS','OND'])
print(importance.sort_values(ascending=False))

print("Overall Conclusion: \n This project analyzed rainfall patterns and crop production across India, highlighting strong seasonal and regional variations. The study found that while rainfall influences agricultural output, it does not have a strictly linear relationship with crop production. Certain crops, especially Kharif crops, are highly dependent on rainfall, whereas others are less affected due to irrigation. State-wise analysis revealed disparities in productivity, indicating the role of infrastructure and farming practices. Overall, both rainfall and cultivated area play important roles in determining agricultural performance."
)