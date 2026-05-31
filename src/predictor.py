"""
predictor.py - Property Price Prediction with Machine Learning
==============================================================
Seneca CPA skills demonstrated:
- scikit-learn Random Forest (Data Structures & Algorithms / App Dev)
- Feature engineering and encoding (Database Systems)
- Model validation: train/test split, metrics (Software Testing)
- OOP design for reusable ML pipeline (OOP in C++ / Software Analysis)
"""

import pandas as pd
import numpy as np
import glob
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score


class PricePredictor:
    """
    Trains a Random Forest model to predict Toronto property prices.
    Demonstrates end-to-end ML pipeline: prepare → train → evaluate → predict.
    """

    FEATURES = ["bedrooms", "bathrooms", "sqft", "lot_size",
                 "property_age", "neighbourhood_enc", "property_type_enc"]

    def __init__(self, df: pd.DataFrame = None, data_dir: str = "data"):
        if df is not None:
            self.df = df.copy()
        else:
            self.df = self._load_latest(data_dir)

        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        )
        self._nb_encoder   = LabelEncoder()
        self._type_encoder = LabelEncoder()
        self._trained      = False

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def train_and_evaluate(self) -> dict:
        """Prepare data, train the model, and print evaluation metrics."""
        X, y = self._prepare_features()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        print("\n🤖 Training Random Forest model...")
        self.model.fit(X_train, y_train)
        self._trained = True

        y_pred = self.model.predict(X_test)
        mae    = mean_absolute_error(y_test, y_pred)
        r2     = r2_score(y_test, y_pred)

        print(f"  Mean Absolute Error : ${mae:,.0f}")
        print(f"  R² Score            : {r2:.4f}  ({r2*100:.1f}% variance explained)")

        self._print_feature_importance(X.columns.tolist())

        return {"mae": mae, "r2": r2}

    def predict(self, neighbourhood: str, property_type: str,
                bedrooms: int, bathrooms: int, sqft: int,
                lot_size: int = 0, year_built: int = 2000) -> float:
        """
        Predict price for a custom property.
        Encodes categorical inputs using the fitted label encoders.
        """
        if not self._trained:
            self.train_and_evaluate()

        property_age = 2024 - year_built

        # Handle unseen labels gracefully
        nb_enc = self._safe_encode(self._nb_encoder, neighbourhood)
        pt_enc = self._safe_encode(self._type_encoder, property_type)

        row = pd.DataFrame([{
            "bedrooms":          bedrooms,
            "bathrooms":         bathrooms,
            "sqft":              sqft,
            "lot_size":          lot_size,
            "property_age":      property_age,
            "neighbourhood_enc": nb_enc,
            "property_type_enc": pt_enc,
        }])

        price = self.model.predict(row)[0]
        print(f"\n🏷️  Predicted price: ${price:,.0f}")
        return price

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _prepare_features(self):
        """Encode categoricals and return feature matrix X and target y."""
        df = self.df.copy()
        df["neighbourhood_enc"]  = self._nb_encoder.fit_transform(df["neighbourhood"])
        df["property_type_enc"]  = self._type_encoder.fit_transform(df["property_type"])

        X = df[self.FEATURES]
        y = df["price"]
        return X, y

    def _print_feature_importance(self, feature_names: list) -> None:
        importance = pd.Series(
            self.model.feature_importances_, index=feature_names
        ).sort_values(ascending=False)
        print("\n📌 Feature Importance:")
        for feat, imp in importance.items():
            bar = "█" * int(imp * 40)
            print(f"  {feat:<22} {bar}  {imp*100:.1f}%")

    def _safe_encode(self, encoder: LabelEncoder, value: str) -> int:
        """Return encoded int; falls back to 0 if label is unseen."""
        try:
            return encoder.transform([value])[0]
        except ValueError:
            return 0

    def _load_latest(self, data_dir: str) -> pd.DataFrame:
        files = glob.glob(os.path.join(data_dir, "toronto_properties_*.csv"))
        if not files:
            raise FileNotFoundError("No data files found. Run data_collector.py first.")
        return pd.read_csv(max(files, key=os.path.getctime))


if __name__ == "__main__":
    predictor = PricePredictor()
    predictor.train_and_evaluate()
    predictor.predict(
        neighbourhood="North York",
        property_type="Condo Apartment",
        bedrooms=2, bathrooms=2,
        sqft=900, year_built=2018,
    )
