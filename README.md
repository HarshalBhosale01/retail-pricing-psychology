# Retail Pricing Psychology Intelligence Platform

> **Does ₹999 Actually Work?** — A Big Data Pipeline to Measure How Charm Pricing Influences Purchase Decisions Across 5 Lakh+ Indian Retail Transactions

[Python](https://img.shields.io/badge/Python-3.13-blue)
[PySpark](https://img.shields.io/badge/PySpark-3.5.0-orange)
[Delta Lake](https://img.shields.io/badge/Delta_Lake-3.2.0-blue)
[dbt](https://img.shields.io/badge/dbt-1.7.0-red)

---

## Problem Statement

Indian retailers apply charm pricing (₹999, ₹499, ₹1999) as a blanket strategy across all products and customer segments — without ever measuring whether it actually works for their specific context.

This project builds an end-to-end big data pipeline that processes **5 lakh+ retail transactions** to answer:

| # | Business Question |

| Q1 | Does ₹X99 charm pricing actually convert better than ₹X000 round pricing — per category? |
| Q2 | Which customer segments are most influenced by charm pricing? |
| Q3 | Which price endings (₹X99 vs ₹X49 vs ₹X95 vs ₹X00) perform best? |
| Q4 | What is the actual revenue impact (₹) of charm vs round pricing? |
| Q5 | Do Tier 1 / Tier 2 / Tier 3 city customers respond differently? |
| Q6 | Where should retailers switch to round pricing to earn more revenue? |

---

## Architecture — Medallion Data Lakehouse

CSV Source
↓
PySpark Ingest
↓
🥉 Bronze Layer (Delta Lake)     ← Raw data, exactly as received
↓
PySpark Clean + Classify
↓
🥈 Silver Layer (Delta Lake)     ← Cleaned, price classified, customer segmented
↓
PySpark Aggregations
↓
🥇 Gold Layer (Delta Lake)       ← 6 business metric tables
↓
Spark SQL Queries
↓
Plotly Interactive Dashboard

---

##  Tech Stack

| Tool | Version | Role |
|------|---------|------|
| **PySpark** | 3.5.0 | Large-scale data processing |
| **Delta Lake** | 3.2.0 | Reliable lakehouse storage (ACID + time travel) |
| **Spark SQL** | 3.5.0 | Business analytics queries on Gold layer |
| **dbt Core** | 1.7.0 | Modular SQL transformation models |
| **Apache Airflow** | 2.x | Pipeline orchestration and scheduling |
| **Plotly** | 6.8.0 | Interactive business dashboard |
| **Python** | 3.13 | Core language |

---

##  Novel Business Metrics

These custom metrics are the key analytical contribution of this project:

| Metric | Definition | Insight |
|--------|-----------|---------|
| **Charm Price Conversion Rate** | % of purchases at ₹X99 prices | Is charm pricing effective per category? |
| **Left Digit Effect Score** | Charm conv rate / Round conv rate | Score >1.0 = charm wins; <1.0 = round wins |
| **Segment Susceptibility Index** | Per-segment charm response (0-1) | Which customers respond most to ₹X99? |
| **Revenue Delta** | Round price revenue − Charm price revenue | Where is money being left on the table? |

---

##  Key Findings
 Charm pricing outperforms round pricing across ALL 7 categories
 Average Left Digit Effect Score: 1.19x (charm converts 19% more)
 Watches: highest effect score (1.20x)
 Loyal customers: most susceptible (index 1.04)
 New customers: least susceptible (index 0.35)
 Watches Luxury: ₹12.3 lakh revenue delta opportunity
 Electronics Luxury: ₹12.1 lakh revenue delta opportunity
 X49 price ending outperforms X99 in most categories


## Project Structure
retail_pricing_project/
├── generate_data.py              ← Synthetic dataset generator (5 lakh rows)
├── notebooks/
│   ├── phase1_bronze.py          ← CSV → Bronze Delta table
│   ├── phase2_silver.py          ← Bronze → Silver (clean + classify + segment)
│   ├── phase3_gold.py            ← Silver → Gold (6 business metric tables)
│   └── phase4_dashboard.py       ← Gold → Spark SQL + Plotly dashboard
├── dashboard/
│   ├── dashboard.html            ← Main interactive dashboard
│   ├── chart1_charm_vs_round.html
│   ├── chart2_left_digit_effect.html
│   ├── chart3_segment_susceptibility.html
│   ├── chart4_revenue_delta.html
│   ├── chart5_price_ending.html
│   └── chart6_city_tier.html
├── data/                         ← (gitignored — generated locally)
│   ├── raw/                      ← Source CSV
│   ├── bronze/                   ← Bronze Delta tables
│   ├── silver/                   ← Silver Delta tables
│   └── gold/                     ← Gold Delta tables
└── README.md

---

## 🚀 How to Run

### 1. Clone the repo
```bash
git clone https://github.com/HarshalBhosale01/retail-pricing-psychology.git
cd retail-pricing-psychology
```

### 2. Setup virtual environment
```bash
python -m venv venv
venv\Scripts\activate
pip install pyspark==3.5.0 delta-spark==3.2.0 dbt-core==1.7.0 dbt-spark==1.7.0 jupyter pandas matplotlib plotly
```

### 3. Generate dataset
```bash
python generate_data.py
```

### 4. Run pipeline phases
```bash
python notebooks/phase1_bronze.py
python notebooks/phase2_silver.py
python notebooks/phase3_gold.py
python notebooks/phase4_dashboard.py
```

### 5. Open dashboard
```bash
start dashboard\dashboard.html
```

## 👤 Author

**Harshal Bhosale**
PGCP-BDA — Centre for Development of Advanced Computing (CDAC)
GitHub: [@HarshalBhosale01](https://github.com/HarshalBhosale01)