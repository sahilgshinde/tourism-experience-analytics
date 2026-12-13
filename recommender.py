"""
Inference helper for Personalized Attraction Recommendations
Supports: Collaborative Filtering, Content-Based Filtering, Hybrid, and Cold-Start Demographic Filtering.
"""

import numpy as np
import pandas as pd


def recommend_for_user(
    user_id: int,
    rec_bundle: dict,
    method: str = "hybrid",
    top_n: int = 5,
    preferred_type: str = "All",
) -> pd.DataFrame:
    """Return top-N recommended attractions for an existing or new (cold-start) user."""
    item_meta = rec_bundle["item_meta"].copy()
    item_ids = rec_bundle["item_ids"]
    user_to_idx = rec_bundle["user_to_idx"]

    if method == "collaborative":
        sim_matrix = rec_bundle["item_sim_cf"]
    elif method == "content":
        sim_matrix = rec_bundle["item_sim_cb"]
    else:
        sim_matrix = rec_bundle["item_sim_hybrid"]

    if user_id in user_to_idx:
        u_idx = user_to_idx[user_id]
        user_ratings = rec_bundle["user_item_matrix"][u_idx].toarray().flatten()
        visited_indices = np.where(user_ratings > 0)[0]

        if len(visited_indices) > 0:
            scores = np.zeros(len(item_ids))
            for idx in visited_indices:
                scores += sim_matrix[idx] * user_ratings[idx]
            scores /= (np.sum(user_ratings[visited_indices]) + 1e-8)
            # Exclude already visited attractions
            scores[visited_indices] = -1.0
            item_meta["MatchScore"] = scores
            recs = item_meta[item_meta["MatchScore"] >= 0].sort_values(
                by=["MatchScore", "AvgRating"], ascending=False
            )
        else:
            item_meta["MatchScore"] = item_meta["AvgRating"] / 5.0
            recs = item_meta.sort_values(by=["AvgRating", "VisitCount"], ascending=False)
    else:
        # Cold-start user fallback: weighted popularity + quality score
        c = item_meta["AvgRating"].mean()
        m = item_meta["VisitCount"].quantile(0.25)
        v = item_meta["VisitCount"]
        r = item_meta["AvgRating"]
        item_meta["MatchScore"] = ((v / (v + m)) * r + (m / (v + m)) * c) / 5.0
        recs = item_meta.sort_values(by="MatchScore", ascending=False)

    if preferred_type and preferred_type != "All":
        filtered = recs[recs["AttractionType"] == preferred_type]
        if not filtered.empty:
            recs = filtered

    cols = ["AttractionId", "Attraction", "AttractionType", "AttractionCity", "AttractionCountry", "AvgRating", "VisitCount", "MatchScore"]
    return recs[cols].head(top_n).reset_index(drop=True)
