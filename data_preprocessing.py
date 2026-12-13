"""
Data Cleaning, Relational Merging, and Feature Engineering Pipeline
Project: Tourism Experience Analytics: Classification, Prediction, and Recommendation System
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib


def load_raw_tables(raw_dir: str = "data/raw") -> dict:
    """Load all 9 relational Excel tables from the Tourism Dataset."""
    files = {
        "transaction": "Transaction.xlsx",
        "user": "User.xlsx",
        "city": "City.xlsx",
        "country": "Country.xlsx",
        "region": "Region.xlsx",
        "continent": "Continent.xlsx",
        "item": "Item.xlsx",
        "type": "Type.xlsx",
        "mode": "Mode.xlsx",
    }
    tables = {}
    for key, fname in files.items():
        path = os.path.join(raw_dir, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing {path}. Place all 9 Excel dataset files inside '{raw_dir}/'."
            )
        tables[key] = pd.read_excel(path)
        print(f"Loaded {fname}: {tables[key].shape}")
    return tables


def clean_and_merge(tables: dict) -> pd.DataFrame:
    """Clean anomalies, standardize keys, and merge into a consolidated master dataset."""
    tx = tables["transaction"].copy()
    user = tables["user"].copy()
    city = tables["city"].copy()
    country = tables["country"].copy()
    region = tables["region"].copy()
    continent = tables["continent"].copy()
    item = tables["item"].copy()
    atype = tables["type"].copy()
    mode = tables["mode"].copy()

    # 1. Deduplicate and validate ratings (valid scale: 1 to 5)
    tx.drop_duplicates(subset=["TransactionId"], inplace=True)
    tx["Rating"] = pd.to_numeric(tx["Rating"], errors="coerce")
    tx = tx[tx["Rating"].between(1, 5)].copy()

    # Validate VisitYear and VisitMonth
    tx["VisitYear"] = pd.to_numeric(tx["VisitYear"], errors="coerce").fillna(tx["VisitYear"].median()).astype(int)
    tx["VisitMonth"] = pd.to_numeric(tx["VisitMonth"], errors="coerce")
    tx = tx[tx["VisitMonth"].between(1, 12)].copy()
    tx["VisitMonth"] = tx["VisitMonth"].astype(int)

    # 2. Standardize join keys as integer IDs
    for df, cols in [
        (tx, ["UserId", "VisitMode", "AttractionId"]),
        (user, ["UserId", "ContinentId", "RegionId", "CountryId", "CityId"]),
        (city, ["CityId", "CountryId"]),
        (country, ["CountryId", "RegionId"]),
        (region, ["RegionId", "ContinentId"]),
        (continent, ["ContinentId"]),
        (item, ["AttractionId", "AttractionCityId", "AttractionTypeId"]),
        (atype, ["AttractionTypeId"]),
        (mode, ["VisitModeId"]),
    ]:
        for c in cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

    # 3. Clean string placeholders ('-' -> 'Unknown') and strip whitespace
    city["CityName"] = city["CityName"].fillna("Unknown").astype(str).str.strip().replace({"-": "Unknown", "": "Unknown"})
    country["Country"] = country["Country"].fillna("Unknown").astype(str).str.strip().replace({"-": "Unknown", "": "Unknown"})
    region["Region"] = region["Region"].fillna("Unknown").astype(str).str.strip().replace({"-": "Unknown", "": "Unknown"})
    continent["Continent"] = continent["Continent"].fillna("Unknown").astype(str).str.strip().replace({"-": "Unknown", "": "Unknown"})
    atype["AttractionType"] = atype["AttractionType"].fillna("Other").astype(str).str.strip()
    mode["VisitMode"] = mode["VisitMode"].fillna("Unknown").astype(str).str.strip().replace({"-": "Unknown", "": "Unknown"})
    item["Attraction"] = item["Attraction"].fillna("Unknown Attraction").astype(str).str.strip()
    item["AttractionAddress"] = item["AttractionAddress"].fillna("Not Provided").astype(str).str.strip()

    # Remove invalid visit mode rows (VisitModeId == 0)
    tx = tx[tx["VisitMode"] > 0].copy()

    # 4. Merge VisitMode lookup
    df = tx.merge(
        mode.rename(columns={"VisitModeId": "VisitMode", "VisitMode": "VisitModeName"}),
        on="VisitMode",
        how="left",
    )
    df["VisitModeName"] = df["VisitModeName"].fillna("Unknown")

    # 5. Merge User & User Geography
    user_geo = (
        user.merge(city[["CityId", "CityName"]], on="CityId", how="left")
        .merge(country[["CountryId", "Country"]], on="CountryId", how="left")
        .merge(region[["RegionId", "Region"]], on="RegionId", how="left")
        .merge(continent[["ContinentId", "Continent"]], on="ContinentId", how="left")
    )
    user_geo.rename(
        columns={
            "CityName": "UserCity",
            "Country": "UserCountry",
            "Region": "UserRegion",
            "Continent": "UserContinent",
        },
        inplace=True,
    )
    df = df.merge(user_geo, on="UserId", how="left")

    # Fill missing user geography after join
    for col in ["UserCity", "UserCountry", "UserRegion", "UserContinent"]:
        df[col] = df[col].fillna("Unknown")
    for col in ["ContinentId", "RegionId", "CountryId", "CityId"]:
        df[col] = df[col].fillna(0).astype(int)

    # 6. Merge Attraction & Attraction Geography / Type
    item_full = (
        item.merge(atype, on="AttractionTypeId", how="left")
        .merge(
            city[["CityId", "CityName", "CountryId"]].rename(
                columns={"CityId": "AttractionCityId", "CityName": "AttractionCity", "CountryId": "AttractionCountryId"}
            ),
            on="AttractionCityId",
            how="left",
        )
        .merge(
            country[["CountryId", "Country"]].rename(
                columns={"CountryId": "AttractionCountryId", "Country": "AttractionCountry"}
            ),
            on="AttractionCountryId",
            how="left",
        )
    )
    df = df.merge(item_full, on="AttractionId", how="left")
    df["AttractionType"] = df["AttractionType"].fillna("Other")
    df["AttractionCity"] = df["AttractionCity"].fillna("Unknown")
    df["AttractionCountry"] = df["AttractionCountry"].fillna("Unknown")

    return df


def engineer_features(df: pd.DataFrame, artifacts_dir: str = "models") -> pd.DataFrame:
    """Create user-level, attraction-level, and temporal features without target leakage."""
    os.makedirs(artifacts_dir, exist_ok=True)
    df = df.copy()

    # Seasonality & cyclical month features
    df["VisitQuarter"] = ((df["VisitMonth"] - 1) // 3) + 1
    df["MonthSin"] = np.sin(2 * np.pi * df["VisitMonth"] / 12.0)
    df["MonthCos"] = np.cos(2 * np.pi * df["VisitMonth"] / 12.0)
    df["IsDomestic"] = (df["CountryId"] == df["AttractionCountryId"]).astype(int)

    # User behavioral aggregations
    user_stats = (
        df.groupby("UserId")
        .agg(
            UserTotalVisits=("TransactionId", "count"),
            UserAvgRating=("Rating", "mean"),
            UserRatingStd=("Rating", "std"),
            UserUniqueAttractions=("AttractionId", "nunique"),
        )
        .reset_index()
    )
    user_stats["UserRatingStd"] = user_stats["UserRatingStd"].fillna(0.0)

    # Attraction popularity & quality aggregations
    attr_stats = (
        df.groupby("AttractionId")
        .agg(
            AttractionTotalVisits=("TransactionId", "count"),
            AttractionAvgRating=("Rating", "mean"),
            AttractionRatingStd=("Rating", "std"),
        )
        .reset_index()
    )
    attr_stats["AttractionRatingStd"] = attr_stats["AttractionRatingStd"].fillna(0.0)

    df = df.merge(user_stats, on="UserId", how="left")
    df = df.merge(attr_stats, on="AttractionId", how="left")

    # Label encode high-cardinality & categorical features for tree models
    cat_cols = [
        "UserContinent",
        "UserRegion",
        "UserCountry",
        "UserCity",
        "AttractionType",
        "AttractionCity",
        "AttractionCountry",
        "VisitModeName",
    ]
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[f"{col}_Encoded"] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    # Normalized rating column (Z-score) for collaborative filtering / analysis
    scaler = StandardScaler()
    df["Rating_Normalized"] = scaler.fit_transform(df[["Rating"]])

    joblib.dump(encoders, os.path.join(artifacts_dir, "label_encoders.joblib"))
    joblib.dump(scaler, os.path.join(artifacts_dir, "rating_scaler.joblib"))

    return df


def run_pipeline(raw_dir: str = "data/raw", processed_dir: str = "data/processed", artifacts_dir: str = "models"):
    os.makedirs(processed_dir, exist_ok=True)
    tables = load_raw_tables(raw_dir)
    cleaned_df = clean_and_merge(tables)
    featured_df = engineer_features(cleaned_df, artifacts_dir=artifacts_dir)

    out_path = os.path.join(processed_dir, "tourism_cleaned.csv")
    featured_df.to_csv(out_path, index=False)
    print(f"Saved cleaned dataset to {out_path} with shape {featured_df.shape}")
    return featured_df


if __name__ == "__main__":
    run_pipeline()
