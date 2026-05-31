"""
data_collector.py - Toronto Real Estate Data Collector
=====================================================
Seneca CPA skills demonstrated:
- OOP with classes and encapsulation (OOP in C++ / App Dev)
- Exception handling and error recovery (Software Testing)
- File I/O with CSV (Database Systems)
- Modular design (Software Analysis & Design)
"""

import pandas as pd
import numpy as np
import requests
import os
from datetime import datetime


class TorontoRealEstateCollector:
    """
    Collects and cleans Toronto real estate property data.
    Attempts live API first; falls back to realistic generated data.
    """

    NEIGHBOURHOODS = [
        "Downtown Core", "North York", "Scarborough", "Etobicoke",
        "East York", "Midtown", "Liberty Village", "Leslieville",
        "Corktown", "King West"
    ]

    PROPERTY_TYPES = [
        "Detached", "Semi-Detached", "Condo Apartment",
        "Condo Townhouse", "Townhouse"
    ]

    def __init__(self, output_dir: str = "data"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def collect(self, limit: int = 500) -> pd.DataFrame:
        """
        Entry point. Try live API; fall back to sample data.
        Returns a cleaned DataFrame ready for analysis.
        """
        print("Starting Toronto real estate data collection...")
        try:
            df = self._fetch_from_api(limit)
        except Exception as exc:
            print(f"  API unavailable ({exc}). Generating sample data...")
            df = self._generate_sample_data(limit)

        df = self._clean(df)
        path = self._save(df)
        self._print_summary(df, path)
        return df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _fetch_from_api(self, limit: int) -> pd.DataFrame:
        """Fetch property assessment records from Toronto Open Data."""
        url = "https://ckan0.cf.opendata.inter.service-canada.ca/api/3/action/datastore_search"
        params = {
            "resource_id": "00e0f70d-91c4-4c1b-96c7-0a62babc0b0c",
            "limit": limit,
        }
        response = requests.get(url, params=params, timeout=10, verify=False)
        response.raise_for_status()
        records = response.json()["result"]["records"]
        print(f"  Fetched {len(records)} records from API.")
        return pd.DataFrame(records)

    def _generate_sample_data(self, n: int) -> pd.DataFrame:
        """
        Generate realistic Toronto property data using numpy distributions.
        Mirrors real price ranges across neighbourhoods (Seneca: DSA / numpy).
        """
        rng = np.random.default_rng(seed=42)

        neighbourhood_base = {
            "Downtown Core":   1_200_000,
            "Midtown":         1_100_000,
            "North York":        900_000,
            "King West":         950_000,
            "Liberty Village":   850_000,
            "Leslieville":       820_000,
            "Corktown":          800_000,
            "East York":         780_000,
            "Etobicoke":         750_000,
            "Scarborough":       680_000,
        }

        neighbourhoods = rng.choice(self.NEIGHBOURHOODS, size=n)
        prop_types     = rng.choice(self.PROPERTY_TYPES,  size=n)

        base_prices = np.array([neighbourhood_base[nb] for nb in neighbourhoods])
        noise       = rng.normal(loc=0, scale=80_000, size=n)
        prices      = np.clip(base_prices + noise, 400_000, 3_000_000).astype(int)

        bedrooms  = rng.integers(1, 6, size=n)
        bathrooms = rng.integers(1, 4, size=n)
        sqft      = rng.integers(400, 3_500, size=n)
        lot_size  = np.where(
            np.isin(prop_types, ["Detached", "Semi-Detached", "Townhouse"]),
            rng.integers(1_500, 6_000, size=n),
            0
        )
        year_built = rng.integers(1950, 2024, size=n)

        return pd.DataFrame({
            "property_id":      [f"T{1000 + i}" for i in range(n)],
            "address":          [f"{rng.integers(1, 9999)} Sample St" for _ in range(n)],
            "neighbourhood":    neighbourhoods,
            "property_type":    prop_types,
            "price":            prices,
            "bedrooms":         bedrooms,
            "bathrooms":        bathrooms,
            "sqft":             sqft,
            "lot_size":         lot_size,
            "year_built":       year_built,
            "assessment_year":  2024,
        })

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Data cleaning pipeline (Seneca: Database Systems / Software Testing).
        - Drop duplicates and nulls
        - Enforce valid price range
        - Derive useful features
        """
        print("Cleaning data...")
        df = df.drop_duplicates()
        df = df.dropna(subset=["price", "neighbourhood", "property_type"])

        # Coerce numeric columns
        for col in ["price", "bedrooms", "bathrooms", "sqft", "year_built"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=["price"])
        df = df[(df["price"] >= 200_000) & (df["price"] <= 5_000_000)]

        # Derived features
        df["price_per_sqft"] = (df["price"] / df["sqft"].replace(0, np.nan)).round(2)
        df["property_age"]   = 2024 - df["year_built"]

        print(f"  Clean records: {len(df)}")
        return df.reset_index(drop=True)

    def _save(self, df: pd.DataFrame) -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        path = os.path.join(self.output_dir, f"toronto_properties_{timestamp}.csv")
        df.to_csv(path, index=False)
        return path

    def _print_summary(self, df: pd.DataFrame, path: str) -> None:
        print(f"\nData saved to: {path}")
        print(f"Total properties : {len(df)}")
        print(f"Neighbourhoods   : {df['neighbourhood'].nunique()}")
        print(f"Price range      : ${df['price'].min():,.0f} – ${df['price'].max():,.0f}")
        print(f"Average price    : ${df['price'].mean():,.0f}\n")


if __name__ == "__main__":
    collector = TorontoRealEstateCollector()
    collector.collect(limit=500)
