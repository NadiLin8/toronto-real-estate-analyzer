"""
analyzer.py - Toronto Real Estate Market Analyzer
==================================================
Seneca CPA skills demonstrated:
- Pandas/NumPy for statistical analysis (Database Systems, DSA)
- OOP encapsulation and method design (OOP in C++)
- Sorting and aggregation algorithms (Data Structures & Algorithms)
- Generating structured reports (Software Analysis & Design)
"""

import pandas as pd
import numpy as np
import glob
import os


class MarketAnalyzer:
    """
    Runs statistical market analysis on cleaned Toronto property data.
    """

    def __init__(self, df: pd.DataFrame = None, data_dir: str = "data"):
        if df is not None:
            self.df = df
        else:
            self.df = self._load_latest(data_dir)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run_full_analysis(self) -> dict:
        """
        Run all analysis modules and return a consolidated results dict.
        """
        print("=" * 55)
        print("     TORONTO REAL ESTATE MARKET ANALYSIS")
        print("=" * 55)

        results = {
            "market_overview":        self.market_overview(),
            "neighbourhood_analysis": self.neighbourhood_analysis(),
            "property_type_analysis": self.property_type_analysis(),
            "investment_opportunities": self.investment_opportunities(),
        }
        return results

    def market_overview(self) -> dict:
        """High-level market statistics."""
        df = self.df
        stats = {
            "total_properties": len(df),
            "avg_price":        df["price"].mean(),
            "median_price":     df["price"].median(),
            "min_price":        df["price"].min(),
            "max_price":        df["price"].max(),
            "std_price":        df["price"].std(),
            "avg_sqft":         df["sqft"].mean(),
            "avg_price_per_sqft": df["price_per_sqft"].mean(),
        }

        print("\n📊 Market Overview")
        print(f"  Total listings  : {stats['total_properties']:,}")
        print(f"  Average price   : ${stats['avg_price']:,.0f}")
        print(f"  Median price    : ${stats['median_price']:,.0f}")
        print(f"  Price range     : ${stats['min_price']:,.0f} – ${stats['max_price']:,.0f}")
        print(f"  Avg $/sqft      : ${stats['avg_price_per_sqft']:,.0f}")
        return stats

    def neighbourhood_analysis(self) -> pd.DataFrame:
        """
        Aggregate price stats by neighbourhood.
        Demonstrates GROUP BY logic mirroring SQL (Seneca: Advanced DB).
        """
        summary = (
            self.df.groupby("neighbourhood")["price"]
            .agg(count="count", mean="mean", median="median",
                 min="min", max="max", std="std")
            .sort_values("median", ascending=False)
            .round(0)
        )

        print("\n🏘️  Neighbourhood Price Summary (sorted by median)")
        print(summary.to_string())
        return summary

    def property_type_analysis(self) -> pd.DataFrame:
        """Aggregate by property type — avg price and price/sqft."""
        summary = (
            self.df.groupby("property_type")
            .agg(
                count=("price", "count"),
                avg_price=("price", "mean"),
                avg_price_per_sqft=("price_per_sqft", "mean"),
            )
            .sort_values("avg_price", ascending=False)
            .round(0)
        )

        print("\n🏠 Property Type Analysis")
        print(summary.to_string())
        return summary

    def investment_opportunities(self, top_n: int = 10) -> pd.DataFrame:
        """
        Score properties by value relative to neighbourhood median.
        Implements a simple algorithmic scoring function (Seneca: DSA).
        """
        nb_median = self.df.groupby("neighbourhood")["price"].transform("median")
        self.df = self.df.copy()
        self.df["value_score"] = (nb_median - self.df["price"]) / nb_median * 100

        top = (
            self.df[self.df["value_score"] > 0]
            .nlargest(top_n, "value_score")[
                ["address", "neighbourhood", "property_type",
                 "price", "sqft", "bedrooms", "value_score"]
            ]
        )

        print(f"\n💡 Top {top_n} Investment Opportunities (% below neighbourhood median)")
        print(top.to_string(index=False))
        return top

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_latest(self, data_dir: str) -> pd.DataFrame:
        files = glob.glob(os.path.join(data_dir, "toronto_properties_*.csv"))
        if not files:
            raise FileNotFoundError("No data files found. Run data_collector.py first.")
        latest = max(files, key=os.path.getctime)
        print(f"Loading data from: {latest}")
        return pd.read_csv(latest)


if __name__ == "__main__":
    analyzer = MarketAnalyzer()
    analyzer.run_full_analysis()
