# Smallholder Farmer Performance Analysis

**Author:** Atoku Emmanuel Iko-Ojo  
**Language:** Python 3  
**Libraries:** pandas, numpy, matplotlib, seaborn, scipy

---

## Project Overview

This project analyses a dataset of 200 smallholder farmers across three regions to uncover patterns in crop yield, fertiliser usage, and the impact of agricultural extension services. It is inspired by real-world data analytics work conducted with smallholder farming communities in Nigeria.

The analysis demonstrates:
- Data loading, inspection, and quality checking
- Descriptive statistics and group-level summaries
- Inferential statistics (ANOVA, t-test, Pearson correlation)
- Data visualisation with matplotlib and seaborn
- Clean, well-documented and reproducible code

---

## Dataset

The dataset is simulated within the script itself (no external file needed to run), but mirrors realistic smallholder farming data. Each record represents one farmer and includes:

| Column | Description |
|---|---|
| `farmer_id` | Unique farmer identifier |
| `region` | Geographic region (North, Central, South) |
| `crop_type` | Crop grown (Maize, Sorghum, Cassava) |
| `farm_size_ha` | Farm size in hectares |
| `fertiliser_kg_per_ha` | Fertiliser applied (kg per hectare) |
| `yield_tonnes_per_ha` | Crop yield (tonnes per hectare) |
| `extension_access` | Whether farmer has access to extension services (Yes/No) |

---

## How to Run

**1. Clone the repository**
```bash
git clone https://github.com/Iko-ojo-tech/farmers-analysis.git
cd farmers-analysis
```

**2. Install required libraries**
```bash
pip install pandas numpy matplotlib seaborn scipy
```

**3. Run the analysis**
```bash
python farmers_analysis.py
```

All outputs (plots and clean CSV) will be saved to the `/outputs/` folder automatically.

---

## Key Findings

- **Regional yield differences are statistically significant** (ANOVA: F=6.81, p=0.001) — Central region farmers record the highest average yield at 4.79 t/ha.
- **Fertiliser use is positively correlated with yield** (r=0.39, p<0.001), suggesting targeted input support could improve output across all regions.
- **Extension access alone did not show a statistically significant yield advantage** in this dataset (p=0.95), which points to potential gaps in service quality or uptake worth investigating further.

---

## Outputs

Running the script generates the following in the `/outputs/` folder:

- `yield_by_region.png` — Boxplot of yield distribution across regions
- `fertiliser_vs_yield.png` — Scatter plot of fertiliser use vs yield, coloured by crop type
- `yield_by_crop_extension.png` — Bar chart of average yield by crop type and extension access
- `correlation_heatmap.png` — Heatmap of correlations between numerical variables
- `farmers_data_clean.csv` — The clean, analysis-ready dataset

---

## Project Structure

```
farmers-analysis/
│
├── farmers_analysis.py     # Main analysis script
├── README.md               # Project documentation (this file)
└── outputs/                # Generated plots and exported data (auto-created)
```

---

## About

This project is part of a portfolio demonstrating applied data science skills in agricultural and social development contexts. It reflects experience working with real farmer datasets, programme monitoring data, and quantitative research methods.
