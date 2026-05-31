# Toronto Real Estate Market Analyzer

An end-to-end data analysis system for the Toronto real estate market — covering data collection, statistical analysis, visualization, and machine learning price prediction.

Built as a portfolio project by Nadi Aung Lin (Seneca Polytechnic — Computer Programming & Analysis).

---

## Features

- **Data Collection** — Toronto Open Data API with automatic fallback to realistic sample data
- **Market Analysis** — neighbourhood comparisons, property type breakdowns, investment scoring
- **Visualization** — 6 professional charts (distribution, heatmap, scatter, dashboard)
- **ML Price Prediction** — Random Forest model identifying key price drivers
- **CLI Interface** — four run modes for different workflows

---

## Tech Stack

| Layer | Tools |
|---|---|
| Data processing | Python, pandas, NumPy |
| Machine learning | scikit-learn (Random Forest, LabelEncoder) |
| Visualization | matplotlib, seaborn |
| Data source | Toronto Open Data API |
| Interface | argparse CLI |

---

## Key Findings

- Average Toronto property price: ~$1,020,000
- Top price drivers: neighbourhood location and square footage
- Neighbourhood premium: up to 43% price difference for similar properties
- Best value areas: Scarborough, East York, Etobicoke

---

## Sample Output

### Neighbourhood Price Comparison
![Neighbourhood Comparison](sample_output/charts/02_neighbourhood_comparison.png)

### Feature Correlation Heatmap
![Correlation Heatmap](sample_output/charts/05_correlation_heatmap.png)

### Investment Dashboard
![Investment Dashboard](sample_output/charts/06_investment_dashboard.png)

---

## Project Structure

```
toronto-real-estate-analyzer/
├── main.py                  # CLI entry point
├── requirements.txt
├── src/
│   ├── data_collector.py    # API + fallback data generation, cleaning
│   ├── analyzer.py          # Statistical market analysis
│   ├── visualizer.py        # Chart generation (6 charts)
│   └── predictor.py         # Random Forest price prediction
├── data/                    # Auto-generated CSV files
└── charts/                  # Auto-generated PNG charts
```

---

## Installation

```bash
git clone https://github.com/NadiLin8/toronto-real-estate-analyzer.git
cd toronto-real-estate-analyzer

python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

---

## Usage

```bash
# Full pipeline: collect → analyse → visualise → predict
python main.py --mode full

# Quick analysis using saved data
python main.py --mode quick

# Interactive price estimator
python main.py --mode interactive

# Data collection only
python main.py --mode collect
```

---

## Seneca CPA Skills Demonstrated

| Course area | Applied in |
|---|---|
| Database Systems / Advanced SQL | Pandas GROUP BY aggregations, relational data structures |
| OOP in C++ | Python class design, encapsulation, method cohesion |
| Data Structures & Algorithms | Sorting, scoring algorithm, feature importance ranking |
| Software Testing | Train/test split, MAE/R² evaluation, edge case handling |
| UNIX Systems Programming | CLI with argparse, file I/O, directory management |
| Software Analysis & Design | Modular pipeline, separation of concerns (MVC-style) |
| Cloud Computing | AWS-ready architecture; data pipeline deployable to EC2/S3 |
