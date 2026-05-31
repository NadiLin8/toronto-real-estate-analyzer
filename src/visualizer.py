"""
visualizer.py - Real Estate Data Visualization Engine
======================================================
Seneca CPA skills demonstrated:
- matplotlib / seaborn for data visualization
- OOP with class-based chart management (OOP in C++)
- File I/O for chart export (UNIX Systems Programming)
- Multi-panel subplot layout (Software Analysis & Design)
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np
import glob
import os


class RealEstateVisualizer:
    """Generates a suite of professional charts from property data."""

    PALETTE = "husl"

    def __init__(self, df: pd.DataFrame = None, data_dir: str = "data",
                 output_dir: str = "charts"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        if df is not None:
            self.df = df
        else:
            self.df = self._load_latest(data_dir)

        sns.set_theme(style="whitegrid", palette=self.PALETTE)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def generate_all(self) -> None:
        """Produce all charts and save to charts/ directory."""
        print("\n📈 Generating visualizations...")
        self._price_distribution()
        self._neighbourhood_comparison()
        self._property_type_breakdown()
        self._price_vs_sqft()
        self._correlation_heatmap()
        self._investment_dashboard()
        print(f"  All charts saved to '{self.output_dir}/'")

    # ------------------------------------------------------------------
    # Individual charts
    # ------------------------------------------------------------------

    def _price_distribution(self) -> None:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(self.df["price"] / 1e6, bins=30, color="#4C72B0", edgecolor="white")
        ax.set_title("Toronto Property Price Distribution", fontsize=14, fontweight="bold")
        ax.set_xlabel("Price (CAD Millions)")
        ax.set_ylabel("Number of Properties")
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("$%.1fM"))
        self._save(fig, "01_price_distribution.png")

    def _neighbourhood_comparison(self) -> None:
        nb_median = (
            self.df.groupby("neighbourhood")["price"]
            .median()
            .sort_values(ascending=True)
        )
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(nb_median.index, nb_median.values / 1e6,
                       color=sns.color_palette(self.PALETTE, len(nb_median)))
        ax.set_title("Median Property Price by Neighbourhood", fontsize=14, fontweight="bold")
        ax.set_xlabel("Median Price (CAD Millions)")
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("$%.1fM"))
        for bar, val in zip(bars, nb_median.values):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                    f"${val/1e6:.2f}M", va="center", fontsize=8)
        plt.tight_layout()
        self._save(fig, "02_neighbourhood_comparison.png")

    def _property_type_breakdown(self) -> None:
        counts = self.df["property_type"].value_counts()
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.pie(counts, labels=counts.index, autopct="%1.1f%%",
               colors=sns.color_palette(self.PALETTE, len(counts)),
               startangle=140, wedgeprops={"edgecolor": "white"})
        ax.set_title("Property Type Distribution", fontsize=14, fontweight="bold")
        self._save(fig, "03_property_type_breakdown.png")

    def _price_vs_sqft(self) -> None:
        fig, ax = plt.subplots(figsize=(10, 6))
        for ptype in self.df["property_type"].unique():
            subset = self.df[self.df["property_type"] == ptype]
            ax.scatter(subset["sqft"], subset["price"] / 1e6,
                       label=ptype, alpha=0.5, s=20)
        ax.set_title("Price vs. Square Footage by Property Type", fontsize=14, fontweight="bold")
        ax.set_xlabel("Square Footage")
        ax.set_ylabel("Price (CAD Millions)")
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%.1fM"))
        ax.legend(fontsize=8)
        plt.tight_layout()
        self._save(fig, "04_price_vs_sqft.png")

    def _correlation_heatmap(self) -> None:
        numeric_cols = ["price", "bedrooms", "bathrooms", "sqft",
                        "lot_size", "year_built", "price_per_sqft"]
        corr = self.df[numeric_cols].corr().round(2)
        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                    center=0, linewidths=0.5, ax=ax)
        ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
        plt.tight_layout()
        self._save(fig, "05_correlation_heatmap.png")

    def _investment_dashboard(self) -> None:
        """
        Side-by-side summary: avg price/sqft per neighbourhood
        and price variability (std dev).
        """
        nb_stats = self.df.groupby("neighbourhood").agg(
            avg_ppsf=("price_per_sqft", "mean"),
            std_price=("price", "std"),
        ).sort_values("avg_ppsf", ascending=False)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle("Investment Analysis Dashboard", fontsize=15, fontweight="bold")

        # Chart 1: avg price per sqft
        ax1.barh(nb_stats.index, nb_stats["avg_ppsf"],
                 color=sns.color_palette("Blues_r", len(nb_stats)))
        ax1.set_title("Avg Price per Sqft")
        ax1.set_xlabel("$/sqft")

        # Chart 2: price variability
        ax2.barh(nb_stats.index, nb_stats["std_price"] / 1e3,
                 color=sns.color_palette("Oranges_r", len(nb_stats)))
        ax2.set_title("Price Variability (Std Dev)")
        ax2.set_xlabel("Std Dev ($000s)")

        plt.tight_layout()
        self._save(fig, "06_investment_dashboard.png")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _save(self, fig: plt.Figure, filename: str) -> None:
        path = os.path.join(self.output_dir, filename)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {filename}")

    def _load_latest(self, data_dir: str) -> pd.DataFrame:
        files = glob.glob(os.path.join(data_dir, "toronto_properties_*.csv"))
        if not files:
            raise FileNotFoundError("No data files found. Run data_collector.py first.")
        return pd.read_csv(max(files, key=os.path.getctime))


if __name__ == "__main__":
    viz = RealEstateVisualizer()
    viz.generate_all()
