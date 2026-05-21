# =============================================================================
# Smallholder Farmer Performance Analysis
# =============================================================================
# Author: Atoku Emmanuel Iko-Ojo
# Description:
#   This script analyses a simulated dataset of smallholder farmers to uncover
#   patterns in crop yield, input usage, and regional performance.
#   It demonstrates data loading, cleaning, exploratory analysis, statistical
#   summaries, and visualisation using Python.
#
# Tools used: pandas, matplotlib, seaborn, scipy
# Dataset: Simulated dataset representative of smallholder farming contexts
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os

# Set a clean visual style for all plots
sns.set_theme(style="whitegrid", palette="muted")

# =============================================================================
# SECTION 1: Generate Simulated Dataset
# =============================================================================
# In a real project, you would load your data with:
#   df = pd.read_csv("farmers_data.csv")
#
# Here we simulate a realistic dataset of 200 smallholder farmers across
# three regions, growing three crop types.

np.random.seed(42)  # Ensures reproducibility

n = 200  # Number of farmers

regions = np.random.choice(["North", "Central", "South"], size=n, p=[0.35, 0.40, 0.25])
crop_types = np.random.choice(["Maize", "Sorghum", "Cassava"], size=n, p=[0.45, 0.30, 0.25])

# Fertiliser usage (kg/hectare) — varies by region
fertiliser = np.where(
    regions == "North",
    np.random.normal(55, 10, n),
    np.where(regions == "Central", np.random.normal(70, 12, n), np.random.normal(45, 8, n))
)
fertiliser = np.clip(fertiliser, 10, 120)  # Realistic bounds

# Yield (tonnes/hectare) — influenced by fertiliser and crop type
base_yield = {"Maize": 2.5, "Sorghum": 1.8, "Cassava": 4.2}
yield_values = np.array([
    base_yield[crop] + 0.03 * fertiliser[i] + np.random.normal(0, 0.4)
    for i, crop in enumerate(crop_types)
])
yield_values = np.clip(yield_values, 0.5, 10)

# Farm size (hectares)
farm_size = np.random.exponential(scale=1.5, size=n).clip(0.5, 8.0).round(1)

# Access to extension services (Yes/No)
extension_access = np.random.choice(["Yes", "No"], size=n, p=[0.4, 0.6])

# Build the DataFrame
df = pd.DataFrame({
    "farmer_id": [f"F{str(i+1).zfill(4)}" for i in range(n)],
    "region": regions,
    "crop_type": crop_types,
    "farm_size_ha": farm_size,
    "fertiliser_kg_per_ha": fertiliser.round(1),
    "yield_tonnes_per_ha": yield_values.round(2),
    "extension_access": extension_access
})

print("=" * 60)
print("SMALLHOLDER FARMER PERFORMANCE ANALYSIS")
print("=" * 60)

# =============================================================================
# SECTION 2: Data Overview & Quality Check
# =============================================================================

print("\n--- Dataset Shape ---")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("\n--- First 5 Records ---")
print(df.head())

print("\n--- Data Types ---")
print(df.dtypes)

print("\n--- Missing Values ---")
print(df.isnull().sum())
# No missing values in this simulated set, but in real data this check is critical

# =============================================================================
# SECTION 3: Descriptive Statistics
# =============================================================================

print("\n--- Summary Statistics (Numerical Columns) ---")
print(df[["farm_size_ha", "fertiliser_kg_per_ha", "yield_tonnes_per_ha"]].describe().round(2))

print("\n--- Farmer Count by Region ---")
print(df["region"].value_counts())

print("\n--- Farmer Count by Crop Type ---")
print(df["crop_type"].value_counts())

# =============================================================================
# SECTION 4: Regional Yield Analysis
# =============================================================================

print("\n--- Average Yield by Region ---")
regional_yield = df.groupby("region")["yield_tonnes_per_ha"].agg(["mean", "median", "std"]).round(2)
print(regional_yield)

# One-way ANOVA: Is yield significantly different across regions?
north = df[df["region"] == "North"]["yield_tonnes_per_ha"]
central = df[df["region"] == "Central"]["yield_tonnes_per_ha"]
south = df[df["region"] == "South"]["yield_tonnes_per_ha"]

f_stat, p_value = stats.f_oneway(north, central, south)
print(f"\nANOVA Test — Regional Yield Differences:")
print(f"  F-statistic: {f_stat:.3f}, p-value: {p_value:.4f}")
if p_value < 0.05:
    print("  Result: Statistically significant difference in yield across regions (p < 0.05)")
else:
    print("  Result: No statistically significant difference detected across regions")

# =============================================================================
# SECTION 5: Impact of Extension Services on Yield
# =============================================================================

print("\n--- Average Yield by Extension Access ---")
ext_yield = df.groupby("extension_access")["yield_tonnes_per_ha"].agg(["mean", "std", "count"]).round(2)
print(ext_yield)

# Independent t-test: Do farmers with extension access yield more?
yes_group = df[df["extension_access"] == "Yes"]["yield_tonnes_per_ha"]
no_group = df[df["extension_access"] == "No"]["yield_tonnes_per_ha"]

t_stat, t_pval = stats.ttest_ind(yes_group, no_group)
print(f"\nT-Test — Extension Access vs Yield:")
print(f"  t-statistic: {t_stat:.3f}, p-value: {t_pval:.4f}")
if t_pval < 0.05:
    print("  Result: Extension access is associated with significantly higher yield (p < 0.05)")
else:
    print("  Result: No statistically significant yield difference based on extension access")

# =============================================================================
# SECTION 6: Correlation Analysis
# =============================================================================

print("\n--- Pearson Correlation: Fertiliser vs Yield ---")
corr, corr_p = stats.pearsonr(df["fertiliser_kg_per_ha"], df["yield_tonnes_per_ha"])
print(f"  r = {corr:.3f}, p-value = {corr_p:.4f}")
if corr_p < 0.05:
    print("  Result: Significant positive correlation between fertiliser use and yield")

# =============================================================================
# SECTION 7: Visualisations
# =============================================================================

output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)

# --- Plot 1: Yield Distribution by Region ---
fig, ax = plt.subplots(figsize=(9, 5))
sns.boxplot(data=df, x="region", y="yield_tonnes_per_ha", palette="Blues", ax=ax)
ax.set_title("Crop Yield Distribution by Region", fontsize=14, fontweight="bold")
ax.set_xlabel("Region", fontsize=12)
ax.set_ylabel("Yield (tonnes/hectare)", fontsize=12)
plt.tight_layout()
plt.savefig(f"{output_dir}/yield_by_region.png", dpi=150)
plt.close()
print("\nPlot saved: yield_by_region.png")

# --- Plot 2: Fertiliser vs Yield Scatter (coloured by crop type) ---
fig, ax = plt.subplots(figsize=(9, 5))
sns.scatterplot(data=df, x="fertiliser_kg_per_ha", y="yield_tonnes_per_ha",
                hue="crop_type", alpha=0.7, ax=ax)
# Add a regression line
m, b = np.polyfit(df["fertiliser_kg_per_ha"], df["yield_tonnes_per_ha"], 1)
x_line = np.linspace(df["fertiliser_kg_per_ha"].min(), df["fertiliser_kg_per_ha"].max(), 100)
ax.plot(x_line, m * x_line + b, color="black", linewidth=1.5, linestyle="--", label="Trend line")
ax.set_title("Fertiliser Usage vs Crop Yield", fontsize=14, fontweight="bold")
ax.set_xlabel("Fertiliser (kg/hectare)", fontsize=12)
ax.set_ylabel("Yield (tonnes/hectare)", fontsize=12)
ax.legend(title="Crop Type")
plt.tight_layout()
plt.savefig(f"{output_dir}/fertiliser_vs_yield.png", dpi=150)
plt.close()
print("Plot saved: fertiliser_vs_yield.png")

# --- Plot 3: Average Yield by Crop Type & Extension Access ---
fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(data=df, x="crop_type", y="yield_tonnes_per_ha",
            hue="extension_access", palette="Set2", ax=ax)
ax.set_title("Average Yield by Crop Type and Extension Access", fontsize=14, fontweight="bold")
ax.set_xlabel("Crop Type", fontsize=12)
ax.set_ylabel("Average Yield (tonnes/hectare)", fontsize=12)
ax.legend(title="Extension Access")
plt.tight_layout()
plt.savefig(f"{output_dir}/yield_by_crop_extension.png", dpi=150)
plt.close()
print("Plot saved: yield_by_crop_extension.png")

# --- Plot 4: Correlation Heatmap ---
fig, ax = plt.subplots(figsize=(6, 4))
corr_matrix = df[["farm_size_ha", "fertiliser_kg_per_ha", "yield_tonnes_per_ha"]].corr()
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", ax=ax, linewidths=0.5)
ax.set_title("Correlation Heatmap — Key Numerical Variables", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{output_dir}/correlation_heatmap.png", dpi=150)
plt.close()
print("Plot saved: correlation_heatmap.png")

# =============================================================================
# SECTION 8: Export Clean Dataset
# =============================================================================

df.to_csv(f"{output_dir}/farmers_data_clean.csv", index=False)
print(f"\nClean dataset exported: {output_dir}/farmers_data_clean.csv")

print("\n" + "=" * 60)
print("Analysis complete. All outputs saved to /outputs/")
print("=" * 60)
