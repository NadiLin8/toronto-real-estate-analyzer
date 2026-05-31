"""
main.py - Toronto Real Estate Analyzer — CLI Entry Point
=========================================================
Seneca CPA skills demonstrated:
- argparse CLI design (UNIX Systems Programming / App Dev)
- Modular pipeline orchestration (Software Analysis & Design)
- MVC-style separation of concerns (Application Development MVC)
- Structured program flow (IT Project Management / Capstone)

Usage:
    python main.py --mode full         # collect → analyse → visualise → predict
    python main.py --mode quick        # analyse + visualise from saved data
    python main.py --mode interactive  # enter property details for price estimate
    python main.py --mode collect      # data collection only
"""

import argparse
import sys
import os

# Allow running from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_collector import TorontoRealEstateCollector
from analyzer       import MarketAnalyzer
from visualizer     import RealEstateVisualizer
from predictor      import PricePredictor


# ──────────────────────────────────────────────────────────────────────
# Mode handlers
# ──────────────────────────────────────────────────────────────────────

def run_full():
    """Complete pipeline: collect → analyse → visualise → ML predict."""
    print("\n🏙️  TORONTO REAL ESTATE ANALYZER — FULL PIPELINE\n")

    collector = TorontoRealEstateCollector()
    df = collector.collect(limit=500)

    analyzer = MarketAnalyzer(df=df)
    analyzer.run_full_analysis()

    visualizer = RealEstateVisualizer(df=df)
    visualizer.generate_all()

    predictor = PricePredictor(df=df)
    predictor.train_and_evaluate()
    print("\n✅  Full pipeline complete.")


def run_quick():
    """Analyse + visualise using the most recent saved data file."""
    print("\n🏙️  TORONTO REAL ESTATE ANALYZER — QUICK MODE\n")

    analyzer = MarketAnalyzer()
    analyzer.run_full_analysis()

    visualizer = RealEstateVisualizer()
    visualizer.generate_all()

    print("\n✅  Quick analysis complete.")


def run_interactive():
    """Prompt the user for property details and return a price estimate."""
    print("\n🏙️  TORONTO REAL ESTATE ANALYZER — INTERACTIVE PRICE ESTIMATOR\n")

    neighbourhoods = [
        "Downtown Core", "North York", "Scarborough", "Etobicoke",
        "East York", "Midtown", "Liberty Village", "Leslieville",
        "Corktown", "King West"
    ]
    property_types = [
        "Detached", "Semi-Detached", "Condo Apartment",
        "Condo Townhouse", "Townhouse"
    ]

    print("Available neighbourhoods:")
    for i, nb in enumerate(neighbourhoods, 1):
        print(f"  {i}. {nb}")
    nb_idx = int(input("\nSelect neighbourhood (number): ")) - 1
    neighbourhood = neighbourhoods[nb_idx]

    print("\nProperty types:")
    for i, pt in enumerate(property_types, 1):
        print(f"  {i}. {pt}")
    pt_idx = int(input("Select property type (number): ")) - 1
    property_type = property_types[pt_idx]

    bedrooms   = int(input("Bedrooms: "))
    bathrooms  = int(input("Bathrooms: "))
    sqft       = int(input("Square footage: "))
    year_built = int(input("Year built: "))

    predictor = PricePredictor()
    predictor.train_and_evaluate()
    predictor.predict(
        neighbourhood=neighbourhood,
        property_type=property_type,
        bedrooms=bedrooms,
        bathrooms=bathrooms,
        sqft=sqft,
        year_built=year_built,
    )


def run_collect():
    """Data collection only."""
    collector = TorontoRealEstateCollector()
    collector.collect(limit=500)


# ──────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Toronto Real Estate Market Analyzer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  full         Collect data → analyse → visualise → ML price prediction
  quick        Analyse + visualise from most recent saved data
  interactive  Enter property details for a price estimate
  collect      Data collection only
        """
    )
    parser.add_argument(
        "--mode",
        choices=["full", "quick", "interactive", "collect"],
        default="full",
        help="Pipeline mode (default: full)",
    )
    args = parser.parse_args()

    modes = {
        "full":        run_full,
        "quick":       run_quick,
        "interactive": run_interactive,
        "collect":     run_collect,
    }
    modes[args.mode]()


if __name__ == "__main__":
    main()
