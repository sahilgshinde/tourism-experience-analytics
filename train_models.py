"""
Model Training & Evaluation Script:
1. Regression: Predicting Attraction Ratings (Random Forest, XGBoost, LightGBM)
2. Classification: Predicting User Visit Mode (Random Forest, XGBoost, LightGBM)
3. Recommendation System: Hybrid Collaborative Filtering (SVD/Cosine) + Content-Based Filtering
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb


def train_regression_models(df: pd.DataFrame, models_dir: str = "models") -> dict:
    """Train and compare regression models to predict user Rating (1-5)."""
    # Compute out-of-fold / training-safe aggregate features after splitting to prevent leakage
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    global_mean = train_df["Rating"].mean()
    user_mean = train_df.groupby("UserId")["Rating"].mean()
    user_cnt = train_df.groupby("UserId")["Rating"].count()
    attr_mean = train_df.groupby("AttractionId")["Rating"].mean()
    attr_cnt = train_df.groupby("AttractionId")["Rating"].count()

    for split_df in [train_df, test_df]:
        split_df["TrainUserAvgRating"] = split_df["UserId"].map(user_mean).fillna(global_mean)
        split_df["TrainUserVisits"] = split_df["UserId"].map(user_cnt).fillna(1)
        split_df["TrainAttrAvgRating"] = split_df["AttractionId"].map(attr_mean).fillna(global_mean)
        split_df["TrainAttrVisits"] = split_df["AttractionId"].map(attr_cnt).fillna(1)

    reg_features = [
        "ContinentId",
        "RegionId",
        "CountryId",
        "CityId",
        "VisitYear",
        "VisitMonth",
        "VisitQuarter",
        "MonthSin",
        "MonthCos",
        "VisitMode",
        "AttractionId",
        "AttractionTypeId",
        "AttractionCityId",
        "IsDomestic",
        "TrainUserAvgRating",
        "TrainUserVisits",
        "TrainAttrAvgRating",
        "TrainAttrVisits",
    ]

    X_train, y_train = train_df[reg_features], train_df["Rating"]
    X_test, y_test = test_df[reg_features], test_df["Rating"]

    candidates = {
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=150, max_depth=12, min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
        "XGBRegressor": xgb.XGBRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
        ),
        "LGBMRegressor": lgb.LGBMRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1, verbose=-1
        ),
    }

    results = {}
    best_model = None
    best_rmse = float("inf")
    best_name = ""

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = np.clip(model.predict(X_test), 1.0, 5.0)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))
        results[name] = {"RMSE": round(rmse, 4), "MAE": round(mae, 4), "R2": round(r2, 4)}
        print(f"[Regression] {name} -> RMSE: {rmse:.4f} | MAE: {mae:.4f} | R2: {r2:.4f}")
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model
            best_name = name

    # Save best regression model + lookup priors for inference
    reg_bundle = {
        "model": best_model,
        "model_name": best_name,
        "features": reg_features,
        "global_mean": float(global_mean),
        "user_mean": user_mean.to_dict(),
        "user_cnt": user_cnt.to_dict(),
        "attr_mean": attr_mean.to_dict(),
        "attr_cnt": attr_cnt.to_dict(),
    }
    joblib.dump(reg_bundle, os.path.join(models_dir, "regression_bundle.joblib"), compress=3)
    return results


def train_classification_models(df: pd.DataFrame, models_dir: str = "models") -> dict:
    """Train and compare classifiers to predict VisitMode (Business, Couples, Family, Friends, Solo)."""
    clf_features = [
        "ContinentId",
        "RegionId",
        "CountryId",
        "CityId",
        "VisitYear",
        "VisitMonth",
        "VisitQuarter",
        "MonthSin",
        "MonthCos",
        "AttractionId",
        "AttractionTypeId",
        "AttractionCityId",
        "IsDomestic",
        "UserTotalVisits",
        "UserAvgRating",
        "UserUniqueAttractions",
        "AttractionTotalVisits",
        "AttractionAvgRating",
    ]

    # Encode target VisitModeName cleanly from 0..K-1
    target_encoder = joblib.load(os.path.join(models_dir, "label_encoders.joblib"))["VisitModeName"]
    X = df[clf_features]
    y = df["VisitModeName_Encoded"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=80, max_depth=10, class_weight="balanced_subsample", random_state=42, n_jobs=-1
        ),
        "XGBClassifier": xgb.XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
        ),
        "LGBMClassifier": lgb.LGBMClassifier(
            n_estimators=200, max_depth=7, learning_rate=0.08, class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1
        ),
    }

    results = {}
    best_model = None
    best_f1 = -1.0
    best_name = ""

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = float(accuracy_score(y_test, preds))
        prec = float(precision_score(y_test, preds, average="weighted", zero_division=0))
        rec = float(recall_score(y_test, preds, average="weighted", zero_division=0))
        f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))
        results[name] = {
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1_Weighted": round(f1, 4),
        }
        print(f"[Classification] {name} -> Acc: {acc:.4f} | F1: {f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_name = name

    clf_bundle = {
        "model": best_model,
        "model_name": best_name,
        "features": clf_features,
        "target_classes": list(target_encoder.classes_),
    }
    joblib.dump(clf_bundle, os.path.join(models_dir, "classification_bundle.joblib"), compress=3)
    return results


def build_recommender_artifacts(df: pd.DataFrame, models_dir: str = "models") -> dict:
    """Build Collaborative Filtering (Item-Item Cosine + SVD) and Content-Based Filtering artifacts."""
    # Deduplicate user-attraction pairs by average rating
    ui_df = df.groupby(["UserId", "AttractionId"], as_index=False)["Rating"].mean()

    user_ids = sorted(ui_df["UserId"].unique())
    item_ids = sorted(ui_df["AttractionId"].unique())
    user_to_idx = {u: i for i, u in enumerate(user_ids)}
    item_to_idx = {a: i for i, a in enumerate(item_ids)}

    rows = ui_df["UserId"].map(user_to_idx).values
    cols = ui_df["AttractionId"].map(item_to_idx).values
    vals = ui_df["Rating"].values

    user_item_matrix = csr_matrix((vals, (rows, cols)), shape=(len(user_ids), len(item_ids)))

    # Item-Item Collaborative Similarity
    item_sim_cf = cosine_similarity(user_item_matrix.T)

    # TruncatedSVD Latent Factors for Matrix Factorization
    n_components = min(20, len(item_ids) - 1)
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    user_factors = svd.fit_transform(user_item_matrix)
    item_factors = svd.components_

    # Evaluate SVD reconstruction RMSE on observed interactions
    pred_ratings = np.clip(np.sum(user_factors[rows] * item_factors[:, cols].T, axis=1), 1.0, 5.0)
    svd_rmse = float(np.sqrt(mean_squared_error(vals, pred_ratings)))

    # Content-Based Filtering metadata & TF-IDF similarity
    item_meta = (
        df.groupby("AttractionId")
        .agg(
            Attraction=("Attraction", "first"),
            AttractionType=("AttractionType", "first"),
            AttractionCity=("AttractionCity", "first"),
            AttractionCountry=("AttractionCountry", "first"),
            AttractionAddress=("AttractionAddress", "first"),
            AvgRating=("Rating", "mean"),
            VisitCount=("TransactionId", "count"),
        )
        .reindex(item_ids)
        .reset_index()
    )

    item_meta["content_soup"] = (
        item_meta["AttractionType"].fillna("")
        + " "
        + item_meta["AttractionCity"].fillna("")
        + " "
        + item_meta["AttractionCountry"].fillna("")
        + " "
        + item_meta["Attraction"].fillna("")
    )
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(item_meta["content_soup"])
    item_sim_cb = cosine_similarity(tfidf_matrix)

    # Hybrid Similarity Matrix (60% Collaborative + 40% Content-Based)
    item_sim_hybrid = 0.6 * item_sim_cf + 0.4 * item_sim_cb

    rec_bundle = {
        "user_ids": user_ids,
        "item_ids": item_ids,
        "user_to_idx": user_to_idx,
        "item_to_idx": item_to_idx,
        "user_item_matrix": user_item_matrix,
        "item_sim_cf": item_sim_cf,
        "item_sim_cb": item_sim_cb,
        "item_sim_hybrid": item_sim_hybrid,
        "item_meta": item_meta,
    }
    joblib.dump(rec_bundle, os.path.join(models_dir, "recommender_bundle.joblib"), compress=3)
    print(f"[Recommender] Built Hybrid CF+CB Engine for {len(user_ids)} users & {len(item_ids)} items (SVD RMSE: {svd_rmse:.4f})")
    return {"SVD_Reconstruction_RMSE": round(svd_rmse, 4), "Num_Users": len(user_ids), "Num_Items": len(item_ids)}


def run_training(data_path: str = "data/processed/tourism_cleaned.csv", models_dir: str = "models"):
    os.makedirs(models_dir, exist_ok=True)
    df = pd.read_csv(data_path)
    metrics = {
        "regression": train_regression_models(df, models_dir),
        "classification": train_classification_models(df, models_dir),
        "recommendation": build_recommender_artifacts(df, models_dir),
    }
    with open(os.path.join(models_dir, "metrics_summary.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("All models and metrics saved successfully.")
    return metrics


if __name__ == "__main__":
    run_training()
