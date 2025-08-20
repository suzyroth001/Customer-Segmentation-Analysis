import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os

# -------------------------------
# 1. LOAD DATA
# -------------------------------
data_path = "data/customers.xlsx"
output_folder = "output"
plots_folder = os.path.join(output_folder, "plots")
os.makedirs(plots_folder, exist_ok=True)

print(f"Loading data from {data_path}...")
df = pd.read_excel(data_path)

# -------------------------------
# 2. CLEAN DATA
# -------------------------------
# Strip spaces and normalize categorical columns
for col in ['education', 'marital_status']:
    df[col] = df[col].astype(str).str.strip().str.title()

# Convert numeric columns to correct type
numeric_cols = ['Income', 'MntWines', 'MntFruits', 'MntMeatProducts', 
                'MntFishProducts', 'MntSweetProducts', 'MntRegularProds',
                'MntGoldProds', 'MntTotal', 'NumDealsPurchases', 
                'NumWebPurchases', 'NumCatalogPurchases', 'NumStorePurchases', 
                'NumWebVisitsMonth', 'Age', 'Customer_Days']
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Fill NaNs
df[numeric_cols] = df[numeric_cols].fillna(0)
for col in ['education', 'marital_status']:
    df[col] = df[col].fillna(df[col].mode()[0])

print("Data loaded and cleaned successfully!")

# -------------------------------
# 3. DESCRIPTIVE STATISTICS
# -------------------------------
desc_stats = df.describe()
desc_stats.to_csv(os.path.join(output_folder, "descriptive_statistics.csv"))
print("Descriptive statistics saved.")

# -------------------------------
# 4. PLOTTING
# -------------------------------
# 1. Income distribution
plt.figure(figsize=(8,5))
sns.histplot(df['Income'], bins=30, kde=True, color='skyblue')
plt.title("Income Distribution")
plt.savefig(os.path.join(plots_folder, "income_distribution.png"))
plt.show()

# 2. Age distribution
plt.figure(figsize=(8,5))
sns.histplot(df['Age'], bins=30, kde=True, color='salmon')
plt.title("Age Distribution")
plt.savefig(os.path.join(plots_folder, "age_distribution.png"))
plt.show()

# 3. Income vs Total Spending (scatter)
plt.figure(figsize=(8,5))
sns.scatterplot(x='Income', y='MntTotal', data=df, hue='marital_status', palette='Set2')
plt.title("Income vs Total Spending")
plt.savefig(os.path.join(plots_folder, "income_vs_total.png"))
plt.show()

# 4. Education count
plt.figure(figsize=(8,5))
sns.countplot(x='education', data=df, order=df['education'].value_counts().index, palette='pastel')
plt.title("Education Levels")
plt.savefig(os.path.join(plots_folder, "education_count.png"))
plt.show()

# 5. Marital Status count
plt.figure(figsize=(8,5))
sns.countplot(x='marital_status', data=df, order=df['marital_status'].value_counts().index, palette='muted')
plt.title("Marital Status Distribution")
plt.savefig(os.path.join(plots_folder, "marital_status_count.png"))
plt.show()

# 6. Recency distribution
plt.figure(figsize=(8,5))
sns.histplot(df['Recency'], bins=30, kde=True, color='lightgreen')
plt.title("Recency of Purchases")
plt.savefig(os.path.join(plots_folder, "recency_distribution.png"))
plt.show()

# -------------------------------
# 5. CUSTOMER SEGMENTATION (KMeans)
# -------------------------------
features = ['Income', 'MntTotal', 'Recency', 'NumWebVisitsMonth']
X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=4, random_state=42)
df['Segment'] = kmeans.fit_predict(X_scaled)

# Save segmented data
df.to_csv(os.path.join(output_folder, "segmented_customers.csv"), index=False)
print("Segmented data saved.")

# -------------------------------
# 6. INSIGHTS
# -------------------------------
insights = df.groupby('Segment')[features].mean()
insights.to_csv(os.path.join(output_folder, "segment_insights.csv"))
print("Insights saved.")
print("✅ Project completed successfully!")
