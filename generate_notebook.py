"""
Generate the car_price_prediction.ipynb notebook programmatically.
Run this script once to create the notebook, then open it in Jupyter.
"""
import json
import os

def md(source):
    """Create a markdown cell."""
    if isinstance(source, str):
        source = source.split('\n')
    lines = []
    for i, line in enumerate(source):
        if i < len(source) - 1:
            lines.append(line + '\n')
        else:
            lines.append(line)
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines
    }

def code(source):
    """Create a code cell."""
    if isinstance(source, str):
        source = source.split('\n')
    lines = []
    for i, line in enumerate(source):
        if i < len(source) - 1:
            lines.append(line + '\n')
        else:
            lines.append(line)
    return {
        "cell_type": "code",
        "metadata": {},
        "source": lines,
        "outputs": [],
        "execution_count": None
    }

cells = []

# ============================================================
# CELL 1: Title
# ============================================================
cells.append(md("""# 🚗 Car Price Prediction Model
---
## Project Overview

**Objective:** Build a machine learning model to predict the selling price of used cars based on various features such as brand, model year, fuel type, transmission, kilometers driven, and more.

**Inspired by:** CarDekho Car Price Prediction Model

**ML Workflow:**
1. Data Collection & Loading
2. Exploratory Data Analysis (EDA)
3. Data Preprocessing & Feature Engineering
4. Model Training (Linear Regression, Random Forest, Gradient Boosting)
5. Model Evaluation & Comparison
6. Model Export for Deployment"""))

# ============================================================
# CELL 2: Imports
# ============================================================
cells.append(md("""## 📦 Step 1: Import Libraries"""))

cells.append(code("""# Core Libraries
import pandas as pd
import numpy as np
import os
import pickle
import warnings
warnings.filterwarnings('ignore')

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Configure plot style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

# Machine Learning
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("✅ All libraries imported successfully!")"""))

# ============================================================
# CELL 3: Data Generation
# ============================================================
cells.append(md("""## 📊 Step 2: Data Collection & Loading

We generate a realistic dataset simulating the Indian used car market with **5,000 entries**. The data includes popular brands like Maruti, Hyundai, Honda, Toyota, Tata, Mahindra, and more.

**Features:**
| Feature | Description |
|---------|-------------|
| Brand | Car manufacturer |
| Model | Specific car model |
| Year | Manufacturing year |
| Selling_Price | Price at which the car is being sold (in Lakhs) |
| Present_Price | Current ex-showroom price (in Lakhs) |
| Kms_Driven | Total kilometers driven |
| Fuel_Type | Petrol / Diesel / CNG |
| Seller_Type | Dealer / Individual |
| Transmission | Manual / Automatic |
| Owner | First / Second / Third Owner |
| Engine_CC | Engine displacement in CC |
| Power_BHP | Engine power in BHP |
| Seats | Number of seats |"""))

cells.append(code("""# Set random seed for reproducibility
np.random.seed(42)
n_samples = 5000

# Define brands, models, and price ranges (in Lakhs)
brands_models = {
    'Maruti': ['Swift', 'Alto', 'Baleno', 'WagonR', 'Dzire', 'Vitara Brezza', 'Ertiga', 'Ciaz'],
    'Hyundai': ['i20', 'Creta', 'Venue', 'Verna', 'i10', 'Tucson', 'Santro', 'Aura'],
    'Honda': ['City', 'Amaze', 'WR-V', 'Jazz', 'Civic', 'CR-V'],
    'Toyota': ['Innova', 'Fortuner', 'Glanza', 'Camry', 'Yaris', 'Etios'],
    'Tata': ['Nexon', 'Harrier', 'Tiago', 'Altroz', 'Safari', 'Punch'],
    'Mahindra': ['Scorpio', 'XUV500', 'Thar', 'Bolero', 'XUV300', 'Marazzo'],
    'Ford': ['EcoSport', 'Endeavour', 'Figo', 'Aspire', 'Freestyle'],
    'Renault': ['Kwid', 'Triber', 'Duster', 'Kiger', 'Captur'],
    'Volkswagen': ['Polo', 'Vento', 'Taigun', 'Tiguan', 'Ameo'],
    'BMW': ['3 Series', '5 Series', 'X1', 'X3', 'X5', '7 Series']
}

brand_price_range = {
    'Maruti': (3.5, 12), 'Hyundai': (4, 18), 'Honda': (6, 25),
    'Toyota': (7, 40), 'Tata': (5, 22), 'Mahindra': (6, 30),
    'Ford': (5, 35), 'Renault': (4, 15), 'Volkswagen': (6, 35),
    'BMW': (30, 80)
}

brand_probs = [0.25, 0.20, 0.10, 0.08, 0.10, 0.08, 0.05, 0.05, 0.05, 0.04]
brand_names = list(brands_models.keys())

# Generate the dataset
data = []
for _ in range(n_samples):
    brand = np.random.choice(brand_names, p=brand_probs)
    model = np.random.choice(brands_models[brand])
    year = np.random.randint(2005, 2024)
    fuel_type = np.random.choice(['Petrol', 'Diesel', 'CNG'], p=[0.55, 0.35, 0.10])
    transmission = np.random.choice(['Manual', 'Automatic'], p=[0.65, 0.35])
    seller_type = np.random.choice(['Dealer', 'Individual'], p=[0.45, 0.55])
    owner = np.random.choice(['First Owner', 'Second Owner', 'Third Owner'], p=[0.55, 0.30, 0.15])
    
    low, high = brand_price_range[brand]
    present_price = round(np.random.uniform(low, high), 2)
    
    vehicle_age = 2024 - year
    kms_driven = int(max(500, np.random.normal(vehicle_age * 12000, vehicle_age * 3000 + 1000)))
    
    if brand == 'BMW':
        engine_cc = np.random.choice([1998, 2993, 2998, 2979, 4395])
        power_bhp = round(np.random.uniform(150, 340), 1)
    elif brand in ['Toyota', 'Mahindra', 'Ford']:
        engine_cc = np.random.choice([1197, 1462, 1498, 2393, 2694, 2755])
        power_bhp = round(np.random.uniform(70, 200), 1)
    else:
        engine_cc = np.random.choice([796, 998, 1197, 1248, 1497, 1498])
        power_bhp = round(np.random.uniform(40, 140), 1)
    
    seats = np.random.choice([5, 7, 8], p=[0.70, 0.20, 0.10])
    
    # Calculate selling price with realistic depreciation
    depreciation = 0.15
    base_selling = present_price * ((1 - depreciation) ** vehicle_age)
    
    # Apply feature-based adjustments
    if fuel_type == 'Diesel': base_selling *= 1.05
    elif fuel_type == 'CNG': base_selling *= 0.95
    if transmission == 'Automatic': base_selling *= 1.10
    if owner == 'Second Owner': base_selling *= 0.88
    elif owner == 'Third Owner': base_selling *= 0.75
    if seller_type == 'Dealer': base_selling *= 1.05
    
    # High mileage penalty
    if kms_driven > 100000: base_selling *= 0.92
    
    selling_price = max(0.3, round(base_selling + np.random.normal(0, 0.4), 2))
    
    data.append([brand, model, year, selling_price, present_price, kms_driven,
                 fuel_type, seller_type, transmission, owner, engine_cc, power_bhp, seats])

columns = ['Brand', 'Model', 'Year', 'Selling_Price', 'Present_Price', 'Kms_Driven',
           'Fuel_Type', 'Seller_Type', 'Transmission', 'Owner', 'Engine_CC', 'Power_BHP', 'Seats']

df = pd.DataFrame(data, columns=columns)

# Save to CSV
os.makedirs('data', exist_ok=True)
df.to_csv('data/car_data.csv', index=False)
print(f"✅ Dataset generated successfully!")
print(f"📐 Shape: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"💾 Saved to: data/car_data.csv")"""))

# ============================================================
# CELL 4: Data Exploration
# ============================================================
cells.append(md("""### 🔍 Data Exploration"""))

cells.append(code("""# Display first 10 rows
print("=" * 80)
print("FIRST 10 ROWS OF THE DATASET")
print("=" * 80)
df.head(10)"""))

cells.append(code("""# Dataset info
print("=" * 80)
print("DATASET INFORMATION")
print("=" * 80)
print(f"\\n📐 Shape: {df.shape}")
print(f"\\n📋 Columns: {list(df.columns)}")
print(f"\\n🔢 Data Types:")
print(df.dtypes)
print(f"\\n❌ Missing Values:")
print(df.isnull().sum())"""))

cells.append(code("""# Statistical summary
print("=" * 80)
print("STATISTICAL SUMMARY")
print("=" * 80)
df.describe().round(2)"""))

# ============================================================
# CELL 5: EDA
# ============================================================
cells.append(md("""## 📈 Step 3: Exploratory Data Analysis (EDA)

Let's visualize our data to understand patterns, distributions, and relationships between features."""))

cells.append(code("""# 1. Distribution of Selling Price
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Histogram
axes[0].hist(df['Selling_Price'], bins=50, color='#667eea', edgecolor='white', alpha=0.85)
axes[0].set_title('Distribution of Selling Price', fontweight='bold', fontsize=14)
axes[0].set_xlabel('Selling Price (Lakhs)')
axes[0].set_ylabel('Frequency')
axes[0].axvline(df['Selling_Price'].mean(), color='#e74c3c', linestyle='--', linewidth=2, label=f"Mean: ₹{df['Selling_Price'].mean():.2f}L")
axes[0].axvline(df['Selling_Price'].median(), color='#2ecc71', linestyle='--', linewidth=2, label=f"Median: ₹{df['Selling_Price'].median():.2f}L")
axes[0].legend(fontsize=11)

# Box plot
bp = axes[1].boxplot(df['Selling_Price'], patch_artist=True, 
                      boxprops=dict(facecolor='#667eea', alpha=0.7),
                      medianprops=dict(color='#e74c3c', linewidth=2))
axes[1].set_title('Selling Price Box Plot', fontweight='bold', fontsize=14)
axes[1].set_ylabel('Selling Price (Lakhs)')

plt.tight_layout()
plt.savefig('data/selling_price_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print(f"📊 Selling Price Stats: Mean=₹{df['Selling_Price'].mean():.2f}L | Median=₹{df['Selling_Price'].median():.2f}L | Std=₹{df['Selling_Price'].std():.2f}L")"""))

cells.append(code("""# 2. Brand-wise Analysis
fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# Count by brand
brand_counts = df['Brand'].value_counts()
colors = plt.cm.Set3(np.linspace(0, 1, len(brand_counts)))
bars = axes[0].barh(brand_counts.index, brand_counts.values, color=colors, edgecolor='white', linewidth=0.5)
axes[0].set_title('Number of Cars by Brand', fontweight='bold', fontsize=14)
axes[0].set_xlabel('Count')
for bar, val in zip(bars, brand_counts.values):
    axes[0].text(val + 20, bar.get_y() + bar.get_height()/2, str(val), va='center', fontweight='bold', fontsize=10)

# Average price by brand
brand_avg = df.groupby('Brand')['Selling_Price'].mean().sort_values(ascending=True)
bars2 = axes[1].barh(brand_avg.index, brand_avg.values, color=plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(brand_avg))), edgecolor='white')
axes[1].set_title('Average Selling Price by Brand', fontweight='bold', fontsize=14)
axes[1].set_xlabel('Average Price (Lakhs)')
for bar, val in zip(bars2, brand_avg.values):
    axes[1].text(val + 0.2, bar.get_y() + bar.get_height()/2, f'₹{val:.1f}L', va='center', fontweight='bold', fontsize=10)

plt.tight_layout()
plt.savefig('data/brand_analysis.png', dpi=150, bbox_inches='tight')
plt.show()"""))

cells.append(code("""# 3. Year / Vehicle Age Distribution
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

df['Vehicle_Age'] = 2024 - df['Year']

axes[0].hist(df['Year'], bins=19, color='#f39c12', edgecolor='white', alpha=0.85)
axes[0].set_title('Distribution of Manufacturing Year', fontweight='bold')
axes[0].set_xlabel('Year')
axes[0].set_ylabel('Count')

sns.boxplot(x='Vehicle_Age', y='Selling_Price', data=df[df['Vehicle_Age'] <= 15], ax=axes[1], palette='coolwarm')
axes[1].set_title('Vehicle Age vs Selling Price', fontweight='bold')
axes[1].set_xlabel('Vehicle Age (Years)')
axes[1].set_ylabel('Selling Price (Lakhs)')
axes[1].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.savefig('data/year_analysis.png', dpi=150, bbox_inches='tight')
plt.show()"""))

cells.append(code("""# 4. Correlation Heatmap
numeric_cols = df.select_dtypes(include=[np.number]).columns
correlation = df[numeric_cols].corr()

plt.figure(figsize=(12, 8))
mask = np.triu(np.ones_like(correlation, dtype=bool))
sns.heatmap(correlation, mask=mask, annot=True, fmt='.2f', cmap='RdYlBu_r', 
            center=0, square=True, linewidths=1, linecolor='white',
            cbar_kws={"shrink": 0.8, "label": "Correlation"},
            annot_kws={"size": 11, "fontweight": "bold"})
plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('data/correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()
print("\\n🔑 Key Correlations with Selling_Price:")
selling_corr = correlation['Selling_Price'].drop('Selling_Price').sort_values(ascending=False)
for feat, val in selling_corr.items():
    emoji = "🟢" if abs(val) > 0.5 else "🟡" if abs(val) > 0.3 else "🔴"
    print(f"  {emoji} {feat}: {val:.3f}")"""))

cells.append(code("""# 5. Categorical Feature Analysis
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# Fuel Type vs Selling Price
sns.boxplot(x='Fuel_Type', y='Selling_Price', data=df, ax=axes[0], palette='Set2', width=0.5)
axes[0].set_title('Fuel Type vs Selling Price', fontweight='bold')

# Transmission vs Selling Price
sns.boxplot(x='Transmission', y='Selling_Price', data=df, ax=axes[1], palette='Set3', width=0.4)
axes[1].set_title('Transmission vs Selling Price', fontweight='bold')

# Owner vs Selling Price
sns.boxplot(x='Owner', y='Selling_Price', data=df, ax=axes[2], palette='Pastel1', width=0.5)
axes[2].set_title('Owner Type vs Selling Price', fontweight='bold')
axes[2].tick_params(axis='x', rotation=15)

plt.tight_layout()
plt.savefig('data/categorical_analysis.png', dpi=150, bbox_inches='tight')
plt.show()"""))

cells.append(code("""# 6. Scatter Plots — Key Relationships
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

axes[0].scatter(df['Present_Price'], df['Selling_Price'], alpha=0.3, c='#667eea', s=15, edgecolors='none')
axes[0].set_title('Present Price vs Selling Price', fontweight='bold')
axes[0].set_xlabel('Present Price (Lakhs)')
axes[0].set_ylabel('Selling Price (Lakhs)')
z = np.polyfit(df['Present_Price'], df['Selling_Price'], 1)
p = np.poly1d(z)
x_line = np.linspace(df['Present_Price'].min(), df['Present_Price'].max(), 100)
axes[0].plot(x_line, p(x_line), "r--", linewidth=2, alpha=0.8, label=f'Trend Line')
axes[0].legend()

axes[1].scatter(df['Kms_Driven'], df['Selling_Price'], alpha=0.3, c='#e74c3c', s=15, edgecolors='none')
axes[1].set_title('Kms Driven vs Selling Price', fontweight='bold')
axes[1].set_xlabel('Kilometers Driven')
axes[1].set_ylabel('Selling Price (Lakhs)')

axes[2].scatter(df['Power_BHP'], df['Selling_Price'], alpha=0.3, c='#2ecc71', s=15, edgecolors='none')
axes[2].set_title('Power (BHP) vs Selling Price', fontweight='bold')
axes[2].set_xlabel('Power (BHP)')
axes[2].set_ylabel('Selling Price (Lakhs)')

plt.tight_layout()
plt.savefig('data/scatter_plots.png', dpi=150, bbox_inches='tight')
plt.show()"""))

# ============================================================
# CELL 6: Data Preprocessing
# ============================================================
cells.append(md("""## ⚙️ Step 4: Data Preprocessing & Feature Engineering

Now we prepare our data for machine learning:
1. **Feature Engineering** — Create `Vehicle_Age` from `Year`
2. **Encoding** — Convert categorical variables to numeric
3. **Outlier Handling** — Remove extreme outliers using IQR method
4. **Scaling** — Standardize features for better model performance
5. **Split** — Train/Test split (80/20)"""))

cells.append(code("""# 4.1 Feature Engineering
df_processed = df.copy()

# Create Vehicle_Age and drop Year
df_processed['Vehicle_Age'] = 2024 - df_processed['Year']
df_processed.drop(['Year', 'Model'], axis=1, inplace=True)  # Drop 'Model' (too many unique values)

print("✅ Feature Engineering Complete")
print(f"   - Created 'Vehicle_Age' column")
print(f"   - Dropped 'Year' and 'Model' columns")
print(f"\\n📐 Shape: {df_processed.shape}")
df_processed.head()"""))

cells.append(code("""# 4.2 Encode Categorical Variables
label_encoders = {}
categorical_cols = ['Brand', 'Fuel_Type', 'Seller_Type', 'Transmission', 'Owner']

print("🔄 Encoding Categorical Variables:")
print("-" * 50)
for col in categorical_cols:
    le = LabelEncoder()
    df_processed[col] = le.fit_transform(df_processed[col])
    label_encoders[col] = le
    print(f"  ✅ {col}: {list(le.classes_)} → {list(range(len(le.classes_)))}")

print(f"\\n📐 Shape after encoding: {df_processed.shape}")
df_processed.head()"""))

cells.append(code("""# 4.3 Handle Outliers using IQR Method
def remove_outliers_iqr(dataframe, column, threshold=1.5):
    Q1 = dataframe[column].quantile(0.25)
    Q3 = dataframe[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - threshold * IQR
    upper = Q3 + threshold * IQR
    before = len(dataframe)
    dataframe = dataframe[(dataframe[column] >= lower) & (dataframe[column] <= upper)]
    removed = before - len(dataframe)
    return dataframe, removed

print("🔧 Removing Outliers (IQR Method):")
print("-" * 50)
total_removed = 0
for col in ['Selling_Price', 'Present_Price', 'Kms_Driven', 'Power_BHP']:
    df_processed, removed = remove_outliers_iqr(df_processed, col)
    total_removed += removed
    print(f"  ✅ {col}: removed {removed} outliers")

print(f"\\n📊 Total outliers removed: {total_removed}")
print(f"📐 Shape after outlier removal: {df_processed.shape}")"""))

cells.append(code("""# 4.4 Prepare Features and Target
X = df_processed.drop('Selling_Price', axis=1)
y = df_processed['Selling_Price']

print(f"📊 Features (X): {X.shape}")
print(f"🎯 Target (y): {y.shape}")
print(f"\\n📋 Feature columns: {list(X.columns)}")

# 4.5 Feature Scaling
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)

print(f"\\n✅ Features scaled using StandardScaler")
X_scaled.describe().round(2)"""))

cells.append(code("""# 4.6 Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

print("✅ Train-Test Split Complete (80/20)")
print(f"   🔹 Training set: {X_train.shape[0]} samples")
print(f"   🔹 Testing set:  {X_test.shape[0]} samples")"""))

# ============================================================
# CELL 7: Model Training
# ============================================================
cells.append(md("""## 🤖 Step 5: Model Training

We train three regression models and compare their performance:
1. **Linear Regression** — Simple baseline model
2. **Random Forest Regressor** — Ensemble tree-based model
3. **Gradient Boosting Regressor** — Advanced boosting model"""))

cells.append(code("""# Helper function to evaluate models
def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    results = {
        'Model': name,
        'Train_R2': r2_score(y_train, y_pred_train),
        'Test_R2': r2_score(y_test, y_pred_test),
        'MAE': mean_absolute_error(y_test, y_pred_test),
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred_test)),
    }
    
    print(f"\\n{'='*60}")
    print(f"📊 {name}")
    print(f"{'='*60}")
    print(f"  Train R² Score : {results['Train_R2']:.4f}")
    print(f"  Test R² Score  : {results['Test_R2']:.4f}")
    print(f"  MAE            : ₹{results['MAE']:.4f} Lakhs")
    print(f"  RMSE           : ₹{results['RMSE']:.4f} Lakhs")
    
    return model, results, y_pred_test

print("🚀 Training Models...")"""))

cells.append(code("""# Model 1: Linear Regression
lr_model = LinearRegression()
lr_model, lr_results, lr_preds = evaluate_model(
    "Linear Regression", lr_model, X_train, X_test, y_train, y_test
)"""))

cells.append(code("""# Model 2: Random Forest Regressor
rf_model = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
rf_model, rf_results, rf_preds = evaluate_model(
    "Random Forest Regressor", rf_model, X_train, X_test, y_train, y_test
)"""))

cells.append(code("""# Model 3: Gradient Boosting Regressor
gb_model = GradientBoostingRegressor(n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42)
gb_model, gb_results, gb_preds = evaluate_model(
    "Gradient Boosting Regressor", gb_model, X_train, X_test, y_train, y_test
)"""))

# ============================================================
# CELL 8: Model Comparison
# ============================================================
cells.append(md("""## 📊 Step 6: Model Evaluation & Comparison"""))

cells.append(code("""# Comparison Table
results_df = pd.DataFrame([lr_results, rf_results, gb_results])
results_df = results_df.set_index('Model')

# Highlight the best model
best_model_name = results_df['Test_R2'].idxmax()
print("=" * 70)
print("📊 MODEL COMPARISON TABLE")
print("=" * 70)
print(results_df.round(4).to_string())
print(f"\\n🏆 Best Model: {best_model_name} (R² = {results_df.loc[best_model_name, 'Test_R2']:.4f})")
print("=" * 70)

# Style the comparison
results_df.round(4)"""))

cells.append(code("""# Actual vs Predicted — Best Model
models = {'Linear Regression': lr_preds, 'Random Forest Regressor': rf_preds, 'Gradient Boosting Regressor': gb_preds}

fig, axes = plt.subplots(1, 3, figsize=(20, 6))

for idx, (name, preds) in enumerate(models.items()):
    ax = axes[idx]
    r2 = r2_score(y_test, preds)
    ax.scatter(y_test, preds, alpha=0.4, s=20, c='#667eea', edgecolors='none')
    
    # Perfect prediction line
    min_val = min(y_test.min(), preds.min())
    max_val = max(y_test.max(), preds.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    ax.set_title(f'{name}\\nR² = {r2:.4f}', fontweight='bold', fontsize=12)
    ax.set_xlabel('Actual Price (Lakhs)')
    ax.set_ylabel('Predicted Price (Lakhs)')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

plt.suptitle('Actual vs Predicted Selling Price', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('data/model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()"""))

cells.append(code("""# Feature Importance — Random Forest & Gradient Boosting
fig, axes = plt.subplots(1, 2, figsize=(18, 7))

for idx, (name, model) in enumerate([('Random Forest', rf_model), ('Gradient Boosting', gb_model)]):
    importances = model.feature_importances_
    feature_names = X.columns
    sorted_idx = np.argsort(importances)
    
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(sorted_idx)))
    axes[idx].barh(range(len(sorted_idx)), importances[sorted_idx], color=colors, edgecolor='white')
    axes[idx].set_yticks(range(len(sorted_idx)))
    axes[idx].set_yticklabels(feature_names[sorted_idx], fontsize=11)
    axes[idx].set_title(f'{name} — Feature Importance', fontweight='bold', fontsize=13)
    axes[idx].set_xlabel('Importance Score')
    
    # Add value labels
    for i, (val, idx_val) in enumerate(zip(importances[sorted_idx], sorted_idx)):
        axes[idx].text(val + 0.005, i, f'{val:.3f}', va='center', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('data/feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()"""))

# ============================================================
# CELL 9: Save Model
# ============================================================
cells.append(md("""## 💾 Step 7: Save the Best Model

We save the best-performing model along with the scaler and label encoders for deployment."""))

cells.append(code("""# Select the best model
model_map = {
    'Linear Regression': lr_model,
    'Random Forest Regressor': rf_model,
    'Gradient Boosting Regressor': gb_model
}

best_model = model_map[best_model_name]

# Save model, scaler, and encoders
os.makedirs('model', exist_ok=True)

model_data = {
    'model': best_model,
    'scaler': scaler,
    'label_encoders': label_encoders,
    'feature_columns': list(X.columns),
    'model_name': best_model_name,
    'r2_score': results_df.loc[best_model_name, 'Test_R2'],
    'mae': results_df.loc[best_model_name, 'MAE'],
    'rmse': results_df.loc[best_model_name, 'RMSE'],
    'brands': brand_names,
    'brand_models': brands_models,
}

with open('model/car_price_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print("✅ Model saved successfully!")
print(f"📁 File: model/car_price_model.pkl")
print(f"🏆 Model: {best_model_name}")
print(f"📊 R² Score: {results_df.loc[best_model_name, 'Test_R2']:.4f}")
print(f"📊 MAE: ₹{results_df.loc[best_model_name, 'MAE']:.4f} Lakhs")
print(f"📊 RMSE: ₹{results_df.loc[best_model_name, 'RMSE']:.4f} Lakhs")"""))

# ============================================================
# CELL 10: Prediction Demo
# ============================================================
cells.append(md("""## 🔮 Step 8: Prediction Demo

Let's test our model with a sample car prediction!"""))

cells.append(code("""# Load saved model
with open('model/car_price_model.pkl', 'rb') as f:
    saved_data = pickle.load(f)

loaded_model = saved_data['model']
loaded_scaler = saved_data['scaler']
loaded_encoders = saved_data['label_encoders']
feature_cols = saved_data['feature_columns']

# Sample car details
sample_car = {
    'Brand': 'Hyundai',
    'Fuel_Type': 'Petrol',
    'Seller_Type': 'Individual',
    'Transmission': 'Manual',
    'Owner': 'First Owner',
    'Present_Price': 9.5,
    'Kms_Driven': 35000,
    'Engine_CC': 1197,
    'Power_BHP': 82.0,
    'Seats': 5,
    'Vehicle_Age': 4
}

print("🚗 Sample Car Details:")
print("-" * 40)
for k, v in sample_car.items():
    print(f"  {k}: {v}")

# Encode categorical features
sample_encoded = sample_car.copy()
for col in ['Brand', 'Fuel_Type', 'Seller_Type', 'Transmission', 'Owner']:
    sample_encoded[col] = loaded_encoders[col].transform([sample_car[col]])[0]

# Create DataFrame and scale
sample_df = pd.DataFrame([sample_encoded])[feature_cols]
sample_scaled = loaded_scaler.transform(sample_df)

# Predict
predicted_price = loaded_model.predict(sample_scaled)[0]

print(f"\\n{'='*40}")
print(f"💰 Predicted Selling Price: ₹{predicted_price:.2f} Lakhs")
print(f"{'='*40}")
print(f"\\n📌 That's approximately ₹{predicted_price * 100000:,.0f}")"""))

cells.append(md("""## ✅ Conclusion

### Key Findings:
1. **Present Price** and **Vehicle Age** are the most important features for predicting selling price
2. **Gradient Boosting / Random Forest** significantly outperforms Linear Regression
3. Brand, transmission type, and owner history also play important roles

### Model Performance:
- Best model achieves strong R² score, indicating reliable predictions
- The model is saved and ready for deployment via Flask API

### Next Steps:
- 🌐 Deploy with Flask backend + interactive frontend
- 📱 Run `python app.py` to start the web application
- 🔗 Open `http://localhost:5000` to use the prediction tool

---
*Project built with ❤️ using Python, Scikit-Learn, and Modern Web Technologies*"""))

# ============================================================
# BUILD NOTEBOOK
# ============================================================
notebook = {
    "nbformat": 4,
    "nbformat_minor": 2,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0",
            "mimetype": "text/x-python",
            "codemirror_mode": {
                "name": "ipython",
                "version": 3
            },
            "pygments_lexer": "ipython3",
            "nbconvert_exporter": "python",
            "file_extension": ".py"
        }
    },
    "cells": cells
}

# Write the notebook
output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'car_price_prediction.ipynb')
with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f"✅ Notebook created: {output_path}")
print(f"📊 Total cells: {len(cells)}")
