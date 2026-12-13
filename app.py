"""
Streamlit Application: Tourism Experience Analytics (Executive Dark-Teal UI)
Features:
1. Executive EDA & Tourism Analytics Dashboard (Rich Multi-Chart Visuals, Heatmaps, Seasonality & Sunburst)
2. Visit Mode Classification Predictor (Probability Gauge + Breakdown Chart)
3. Attraction Rating Regression Predictor (Star Gauge + Comparison Benchmark)
4. Personalized Attraction Recommendation Engine (Styled Attraction Cards + Match Score Bars)
5. Model Performance Leaderboard (Visual Metric Comparisons)
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.recommender import recommend_for_user

st.set_page_config(
    page_title="VoyageIQ | Tourism Experience Analytics",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------------------------------------------------------------
# CUSTOM CSS STYLING (Glassmorphism KPI Cards, Hero Banner & Modern UI)
# -------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    /* Main background subtle gradient */
    .stApp {
        background: radial-gradient(circle at 15% 15%, #0F172A 0%, #090D16 65%, #05080F 100%);
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0D1526 0%, #080D1A 100%);
        border-right: 1px solid rgba(56, 189, 248, 0.15);
    }

    /* Hero Header Banner */
    .hero-banner {
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.18) 0%, rgba(20, 184, 166, 0.14) 50%, rgba(99, 102, 241, 0.18) 100%);
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 22px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(14, 165, 233, 0.22);
        color: #38BDF8;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 4px 12px;
        border-radius: 999px;
        border: 1px solid rgba(56, 189, 248, 0.35);
        margin-bottom: 8px;
    }
    .hero-title {
        font-size: 2.0rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0 0 6px 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #94A3B8;
        margin: 0;
    }

    /* Custom KPI Card */
    .kpi-card {
        background: linear-gradient(145deg, rgba(30, 41, 59, 0.72), rgba(15, 23, 42, 0.88));
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-top: 3px solid #0EA5E9;
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.25);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-3px);
        border-color: rgba(56, 189, 248, 0.5);
    }
    .kpi-label {
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 1.85rem;
        font-weight: 800;
        color: #F8FAFC;
        line-height: 1.1;
    }
    .kpi-delta {
        font-size: 0.8rem;
        color: #2DD4BF;
        margin-top: 6px;
        font-weight: 500;
    }

    /* Chart Container Card */
    .section-header {
        font-size: 1.15rem;
        font-weight: 700;
        color: #E2E8F0;
        margin: 8px 0 12px 0;
        padding-left: 10px;
        border-left: 4px solid #14B8A6;
    }

    /* Attraction Recommendation Card */
    .rec-card {
        background: linear-gradient(145deg, rgba(30, 41, 59, 0.65), rgba(15, 23, 42, 0.9));
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 14px;
        padding: 18px 20px;
        margin-bottom: 14px;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
    }
    .rec-rank {
        background: linear-gradient(90deg, #0EA5E9, #14B8A6);
        color: #04101E;
        font-weight: 800;
        font-size: 0.78rem;
        padding: 3px 10px;
        border-radius: 999px;
        display: inline-block;
        margin-bottom: 6px;
    }
    .rec-title {
        font-size: 1.2rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 2px 0;
    }
    .rec-meta {
        font-size: 0.88rem;
        color: #94A3B8;
    }
    .rec-badge {
        display: inline-block;
        background: rgba(20, 184, 166, 0.16);
        color: #2DD4BF;
        border: 1px solid rgba(45, 212, 191, 0.35);
        padding: 2px 10px;
        border-radius: 8px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 8px;
        margin-top: 8px;
    }

    /* Primary Button Upgrade */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #0284C7 0%, #0D9488 100%);
        border: none;
        color: white;
        font-weight: 700;
        padding: 0.6rem 1.4rem;
        border-radius: 10px;
        box-shadow: 0 4px 14px rgba(14, 165, 233, 0.35);
        transition: all 0.2s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(20, 184, 166, 0.45);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PALETTE = ["#38BDF8", "#2DD4BF", "#818CF8", "#F472B6", "#FBBF24", "#34D399", "#A78BFA"]


def style_plotly(fig, height=380):
    """Apply consistent sleek dark-mode styling to all Plotly charts."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(15, 23, 42, 0.55)",
        plot_bgcolor="rgba(15, 23, 42, 0.0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#E2E8F0", size=12),
        height=height,
        margin=dict(l=20, r=20, t=35, b=20),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.12)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.12)"),
    )
    return fig


def render_hero(badge: str, title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badge">{badge}</div>
            <div class="hero-title">{title}</div>
            <div class="hero-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi(col, label: str, value: str, delta: str, accent: str = "#0EA5E9"):
    col.markdown(
        f"""
        <div class="kpi-card" style="border-top-color: {accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta">{delta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_data():
    data_path = "data/processed/tourism_cleaned.csv"
    if not os.path.exists(data_path):
        return None
    return pd.read_csv(data_path)


@st.cache_resource
def load_artifacts():
    if not os.path.exists("models/classification_bundle.joblib"):
        return None, None, None, None
    clf_bundle = joblib.load("models/classification_bundle.joblib")
    reg_bundle = joblib.load("models/regression_bundle.joblib")
    rec_bundle = joblib.load("models/recommender_bundle.joblib")
    metrics = {}
    if os.path.exists("models/metrics_summary.json"):
        with open("models/metrics_summary.json") as f:
            metrics = json.load(f)
    return clf_bundle, reg_bundle, rec_bundle, metrics


df = load_data()
clf_bundle, reg_bundle, rec_bundle, metrics = load_artifacts()

# -------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# -------------------------------------------------------------------------
st.sidebar.markdown(
    """
    <div style="padding: 10px 4px 18px 4px;">
        <div style="font-size: 1.45rem; font-weight: 800; color: #F8FAFC; letter-spacing: -0.02em;">
            🌍 Voyage<span style="color: #38BDF8;">IQ</span>
        </div>
        <div style="font-size: 0.8rem; color: #94A3B8; margin-top: 2px;">
            Tourism Experience Intelligence
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "📊 Executive EDA Dashboard",
        "🗂️ Visit Mode Classifier",
        "⭐ Satisfaction Rating Predictor",
        "🎯 Attraction Recommender",
        "📈 Model Benchmarks",
    ],
)

st.sidebar.divider()
if df is not None:
    st.sidebar.markdown("**Dataset Snapshot**")
    st.sidebar.caption(f"• Records: **{len(df):,}** visits")
    st.sidebar.caption(f"• Travelers: **{df['UserId'].nunique():,}** users")
    st.sidebar.caption(f"• Years: **{int(df['VisitYear'].min())} – {int(df['VisitYear'].max())}**")

if df is None or clf_bundle is None:
    st.error(
        "Processed dataset or trained models not found! Run `python -m src.data_preprocessing` and `python -m src.train_models` first."
    )
    st.stop()

# -------------------------------------------------------------------------
# PAGE 1: EXECUTIVE EDA DASHBOARD
# -------------------------------------------------------------------------
if page == "📊 Executive EDA Dashboard":
    render_hero(
        "GLOBAL TOURISM ANALYTICS",
        "Tourism Experience & Traveler Behavior Dashboard",
        "Interactive exploration of visitor demographics, travel modes, seasonal demand, and attraction satisfaction across 52,930+ trips.",
    )

    # Interactive Global Filter Bar
    with st.expander("🔍 Filter Dashboard Data (Continent & Visit Mode)", expanded=False):
        f1, f2 = st.columns(2)
        sel_continents = f1.multiselect(
            "Filter by Traveler Continent",
            options=sorted(df["UserContinent"].unique()),
            default=sorted(df["UserContinent"].unique()),
        )
        sel_modes = f2.multiselect(
            "Filter by Visit Mode",
            options=sorted(df["VisitModeName"].unique()),
            default=sorted(df["VisitModeName"].unique()),
        )

    fdf = df[df["UserContinent"].isin(sel_continents) & df["VisitModeName"].isin(sel_modes)]
    if fdf.empty:
        st.warning("No records match the selected filters. Resetting to full dataset.")
        fdf = df

    # Top KPI Row
    c1, c2, c3, c4 = st.columns(4)
    render_kpi(c1, "Total Filtered Visits", f"{len(fdf):,}", f"{len(fdf)/len(df)*100:.1f}% of total dataset", "#38BDF8")
    render_kpi(c2, "Unique Travelers", f"{fdf['UserId'].nunique():,}", f"Across {fdf['UserCountry'].nunique()} countries", "#2DD4BF")
    render_kpi(c3, "Attraction Sites", f"{fdf['AttractionId'].nunique():,}", f"{fdf['AttractionType'].nunique()} distinct categories", "#818CF8")
    render_kpi(c4, "Mean Satisfaction", f"{fdf['Rating'].mean():.2f} ★", f"{(fdf['Rating'] >= 4).mean()*100:.1f}% positive (4–5★)", "#FBBF24")

    st.markdown("<br>", unsafe_allow_html=True)

    # Row 1: Donut Chart + Sunburst Hierarchy
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">Traveler Segmentation by Visit Mode</div>', unsafe_allow_html=True)
        vm_counts = fdf["VisitModeName"].value_counts().reset_index()
        vm_counts.columns = ["VisitMode", "Visits"]
        fig_vm = px.pie(
            vm_counts,
            names="VisitMode",
            values="Visits",
            hole=0.55,
            color_discrete_sequence=PALETTE,
        )
        fig_vm.update_traces(textposition="inside", textinfo="percent+label", marker=dict(line=dict(color="#0F172A", width=2)))
        st.plotly_chart(style_plotly(fig_vm, 380), use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Geographic Origin Breakdown (Continent → Visit Mode)</div>', unsafe_allow_html=True)
        sun_df = (
            fdf[fdf["UserContinent"] != "Unknown"]
            .groupby(["UserContinent", "VisitModeName"])
            .size()
            .reset_index(name="Visits")
        )
        fig_sun = px.sunburst(
            sun_df,
            path=["UserContinent", "VisitModeName"],
            values="Visits",
            color="UserContinent",
            color_discrete_sequence=PALETTE,
        )
        st.plotly_chart(style_plotly(fig_sun, 380), use_container_width=True)

    # Row 2: Top 10 Attractions + Seasonality Trend Line
    col3, col4 = st.columns(2)
    with col3:
        st.markdown('<div class="section-header">Top 10 Attractions by Volume & Rating</div>', unsafe_allow_html=True)
        top_attr = (
            fdf.groupby(["Attraction", "AttractionType"])
            .agg(Visits=("TransactionId", "count"), AvgRating=("Rating", "mean"))
            .reset_index()
            .sort_values("Visits", ascending=False)
            .head(10)
        )
        fig_attr = px.bar(
            top_attr,
            x="Visits",
            y="Attraction",
            color="AvgRating",
            orientation="h",
            text="Visits",
            color_continuous_scale="Tealgrn",
            hover_data=["AttractionType", "AvgRating"],
        )
        fig_attr.update_traces(textposition="outside", cliponaxis=False)
        fig_attr.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(style_plotly(fig_attr, 410), use_container_width=True)

    with col4:
        st.markdown('<div class="section-header">Monthly Seasonality & Rating Trend</div>', unsafe_allow_html=True)
        month_names = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
        monthly = (
            fdf.groupby("VisitMonth")
            .agg(Visits=("TransactionId", "count"), AvgRating=("Rating", "mean"))
            .reset_index()
            .sort_values("VisitMonth")
        )
        monthly["Month"] = monthly["VisitMonth"].map(month_names)
        fig_month = px.area(
            monthly,
            x="Month",
            y="Visits",
            markers=True,
            color_discrete_sequence=["#38BDF8"],
            hover_data={"AvgRating": ":.2f"},
        )
        fig_month.update_traces(line=dict(width=3), fillcolor="rgba(56, 189, 248, 0.18)")
        st.plotly_chart(style_plotly(fig_month, 410), use_container_width=True)

    # Row 3: Heatmap of Rating by Attraction Category & Visit Mode
    st.markdown('<div class="section-header">Satisfaction Heatmap: Attraction Category vs. Visit Mode</div>', unsafe_allow_html=True)
    pivot_hm = fdf.pivot_table(index="AttractionType", columns="VisitModeName", values="Rating", aggfunc="mean").round(2)
    fig_hm = px.imshow(
        pivot_hm,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="YlGnBu",
        labels=dict(x="Visit Mode", y="Attraction Category", color="Avg Rating"),
    )
    st.plotly_chart(style_plotly(fig_hm, 460), use_container_width=True)

# -------------------------------------------------------------------------
# PAGE 2: VISIT MODE CLASSIFIER
# -------------------------------------------------------------------------
elif page == "🗂️ Visit Mode Classifier":
    render_hero(
        "MACHINE LEARNING · CLASSIFICATION",
        "Traveler Visit Mode Prediction",
        "Predict whether a visitor is traveling for Business, Couples, Family, Friends, or Solo using demographic and destination context.",
    )

    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        st.markdown('<div class="section-header">1. Configure Traveler & Trip Profile</div>', unsafe_allow_html=True)
        continents = sorted(df["UserContinent"].unique())
        sel_cont = st.selectbox("Traveler Continent", continents)
        sub_df = df[df["UserContinent"] == sel_cont]

        countries = sorted(sub_df["UserCountry"].unique())
        sel_country = st.selectbox("Traveler Country", countries)
        sub_country_df = sub_df[sub_df["UserCountry"] == sel_country]

        cities = sorted(sub_country_df["UserCity"].unique())
        sel_city = st.selectbox("Traveler City", cities)

        attractions = sorted(df["Attraction"].unique())
        sel_attr = st.selectbox("Destination Attraction", attractions)

        c_yr, c_mo = st.columns(2)
        visit_year = c_yr.slider("Visit Year", int(df["VisitYear"].min()), int(df["VisitYear"].max()), 2022)
        visit_month = c_mo.slider("Visit Month", 1, 12, 7)

        predict_btn = st.button("Predict Traveler Segment", type="primary", use_container_width=True)

    with right_col:
        st.markdown('<div class="section-header">2. Classification Output & Confidence Distribution</div>', unsafe_allow_html=True)
        if predict_btn:
            geo_row = sub_country_df[sub_country_df["UserCity"] == sel_city].iloc[0]
            attr_row = df[df["Attraction"] == sel_attr].iloc[0]

            input_row = pd.DataFrame([{
                "ContinentId": geo_row["ContinentId"],
                "RegionId": geo_row["RegionId"],
                "CountryId": geo_row["CountryId"],
                "CityId": geo_row["CityId"],
                "VisitYear": visit_year,
                "VisitMonth": visit_month,
                "VisitQuarter": ((visit_month - 1) // 3) + 1,
                "MonthSin": np.sin(2 * np.pi * visit_month / 12.0),
                "MonthCos": np.cos(2 * np.pi * visit_month / 12.0),
                "AttractionId": attr_row["AttractionId"],
                "AttractionTypeId": attr_row["AttractionTypeId"],
                "AttractionCityId": attr_row["AttractionCityId"],
                "IsDomestic": int(geo_row["CountryId"] == attr_row["AttractionCountryId"]),
                "UserTotalVisits": df["UserTotalVisits"].median(),
                "UserAvgRating": df["Rating"].mean(),
                "UserUniqueAttractions": df["UserUniqueAttractions"].median(),
                "AttractionTotalVisits": attr_row["AttractionTotalVisits"],
                "AttractionAvgRating": attr_row["AttractionAvgRating"],
            }])[clf_bundle["features"]]

            model = clf_bundle["model"]
            pred_idx = model.predict(input_row)[0]
            classes = clf_bundle["target_classes"]
            pred_label = classes[pred_idx]

            mode_icons = {"Business": "💼", "Couples": "💑", "Family": "👨‍👩‍👧‍👦", "Friends": "👯", "Solo": "🎒"}
            icon = mode_icons.get(pred_label, "🧭")

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(input_row)[0]
                top_conf = float(np.max(probs) * 100)
                render_kpi(
                    st,
                    "Predicted Travel Segment",
                    f"{icon} {pred_label}",
                    f"Model Confidence: {top_conf:.1f}% · Active Engine: {clf_bundle['model_name']}",
                    "#2DD4BF",
                )
                prob_df = pd.DataFrame({"Visit Mode": classes, "Probability (%)": np.round(probs * 100, 2)}).sort_values(
                    "Probability (%)", ascending=True
                )
                fig_prob = px.bar(
                    prob_df,
                    x="Probability (%)",
                    y="Visit Mode",
                    orientation="h",
                    text="Probability (%)",
                    color="Probability (%)",
                    color_continuous_scale="Tealgrn",
                )
                fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)
                fig_prob.update_layout(xaxis_range=[0, 105], coloraxis_showscale=False)
                st.plotly_chart(style_plotly(fig_prob, 320), use_container_width=True)
            else:
                render_kpi(st, "Predicted Travel Segment", f"{icon} {pred_label}", f"Engine: {clf_bundle['model_name']}", "#2DD4BF")
        else:
            st.info("Select traveler origin, destination attraction, and visit month on the left, then click **Predict Traveler Segment**.")

# -------------------------------------------------------------------------
# PAGE 3: SATISFACTION RATING PREDICTOR
# -------------------------------------------------------------------------
elif page == "⭐ Satisfaction Rating Predictor":
    render_hero(
        "MACHINE LEARNING · REGRESSION",
        "Attraction Satisfaction Rating Predictor",
        "Forecast expected visitor rating (1.0 to 5.0 stars) to proactively identify service gaps and match travelers with high-satisfaction sites.",
    )

    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        st.markdown('<div class="section-header">1. Trip & Visitor Parameters</div>', unsafe_allow_html=True)
        sel_cont = st.selectbox("User Continent", sorted(df["UserContinent"].unique()), key="reg_cont")
        sub_df = df[df["UserContinent"] == sel_cont]
        sel_country = st.selectbox("User Country", sorted(sub_df["UserCountry"].unique()), key="reg_country")
        sel_mode = st.selectbox("Visit Mode", sorted(df["VisitModeName"].unique()))
        sel_attr = st.selectbox("Attraction", sorted(df["Attraction"].unique()), key="reg_attr")

        c1, c2 = st.columns(2)
        visit_year = c1.number_input("Visit Year", min_value=2013, max_value=2030, value=2022)
        visit_month = c2.slider("Visit Month", 1, 12, 8, key="reg_month")

        reg_btn = st.button("Forecast Expected Rating", type="primary", use_container_width=True)

    with right_col:
        st.markdown('<div class="section-header">2. Satisfaction Gauge & Benchmark</div>', unsafe_allow_html=True)
        if reg_btn:
            geo_row = sub_df[sub_df["UserCountry"] == sel_country].iloc[0]
            attr_row = df[df["Attraction"] == sel_attr].iloc[0]
            mode_id = df[df["VisitModeName"] == sel_mode]["VisitMode"].iloc[0]

            attr_id = attr_row["AttractionId"]
            attr_avg = reg_bundle["attr_mean"].get(attr_id, reg_bundle["global_mean"])
            attr_cnt = reg_bundle["attr_cnt"].get(attr_id, 1)

            input_row = pd.DataFrame([{
                "ContinentId": geo_row["ContinentId"],
                "RegionId": geo_row["RegionId"],
                "CountryId": geo_row["CountryId"],
                "CityId": geo_row["CityId"],
                "VisitYear": visit_year,
                "VisitMonth": visit_month,
                "VisitQuarter": ((visit_month - 1) // 3) + 1,
                "MonthSin": np.sin(2 * np.pi * visit_month / 12.0),
                "MonthCos": np.cos(2 * np.pi * visit_month / 12.0),
                "VisitMode": mode_id,
                "AttractionId": attr_id,
                "AttractionTypeId": attr_row["AttractionTypeId"],
                "AttractionCityId": attr_row["AttractionCityId"],
                "IsDomestic": int(geo_row["CountryId"] == attr_row["AttractionCountryId"]),
                "TrainUserAvgRating": reg_bundle["global_mean"],
                "TrainUserVisits": 1,
                "TrainAttrAvgRating": attr_avg,
                "TrainAttrVisits": attr_cnt,
            }])[reg_bundle["features"]]

            pred_rating = float(np.clip(reg_bundle["model"].predict(input_row)[0], 1.0, 5.0))
            diff = pred_rating - attr_avg

            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=round(pred_rating, 2),
                    number={"suffix": " ★", "font": {"size": 44, "color": "#F8FAFC"}},
                    delta={"reference": round(attr_avg, 2), "increasing": {"color": "#2DD4BF"}, "decreasing": {"color": "#F472B6"}},
                    title={"text": f"Predicted Rating vs. Site Avg ({attr_avg:.2f}★)", "font": {"size": 15, "color": "#94A3B8"}},
                    gauge={
                        "axis": {"range": [1, 5], "tickwidth": 1, "tickcolor": "#94A3B8"},
                        "bar": {"color": "#38BDF8"},
                        "bgcolor": "rgba(30, 41, 59, 0.5)",
                        "steps": [
                            {"range": [1, 2.5], "color": "rgba(244, 114, 182, 0.2)"},
                            {"range": [2.5, 4.0], "color": "rgba(251, 191, 36, 0.2)"},
                            {"range": [4.0, 5.0], "color": "rgba(45, 212, 191, 0.25)"},
                        ],
                    },
                )
            )
            st.plotly_chart(style_plotly(fig_gauge, 340), use_container_width=True)
            st.caption(f"Engine: **{reg_bundle['model_name']}** · Historical Reviews for {sel_attr}: **{attr_cnt:,}**")
        else:
            st.info("Configure visitor profile and target attraction on the left, then click **Forecast Expected Rating**.")

# -------------------------------------------------------------------------
# PAGE 4: ATTRACTION RECOMMENDER
# -------------------------------------------------------------------------
elif page == "🎯 Attraction Recommender":
    render_hero(
        "HYBRID RECOMMENDATION ENGINE",
        "Personalized Attraction Discovery",
        "Combines Item-Item Collaborative Filtering with TF-IDF Content Similarity to rank unvisited attractions tailored to each traveler.",
    )

    c1, c2, c3 = st.columns([1.1, 1.2, 1.0])
    with c1:
        sample_users = rec_bundle["user_ids"][:500]
        user_mode = st.radio("Traveler Profile Mode", ["Existing User ID", "New Visitor (Cold Start)"], horizontal=True)
        if user_mode == "Existing User ID":
            sel_user = st.selectbox("Select User ID", sample_users)
        else:
            sel_user = -1

    with c2:
        method = st.selectbox(
            "Recommendation Strategy",
            ["hybrid", "collaborative", "content"],
            format_func=lambda x: {
                "hybrid": "⚡ Hybrid Engine (60% Collaborative + 40% Content)",
                "collaborative": "👥 Collaborative Filtering (User-Item Cosine)",
                "content": "🏷️ Content-Based Filtering (TF-IDF Attributes)",
            }[x],
        )

    with c3:
        attr_types = ["All"] + sorted(df["AttractionType"].unique().tolist())
        pref_type = st.selectbox("Attraction Category Filter", attr_types)
        top_n = st.slider("Top-N Recommendations", 3, 12, 5)

    if sel_user != -1:
        history = df[df["UserId"] == sel_user][["Attraction", "AttractionType", "AttractionCity", "VisitModeName", "Rating", "VisitYear"]]
        with st.expander(f"📜 Past Travel History for User #{sel_user} ({len(history)} recorded visits)", expanded=False):
            st.dataframe(history, use_container_width=True, hide_index=True)

    recs = recommend_for_user(
        user_id=sel_user,
        rec_bundle=rec_bundle,
        method=method,
        top_n=top_n,
        preferred_type=pref_type,
    )

    st.markdown('<div class="section-header">Recommended Attractions Ranked by Match Score</div>', unsafe_allow_html=True)

    for idx, row in recs.iterrows():
        match_pct = min(max(float(row["MatchScore"]) * 100, 1.0), 99.9)
        st.markdown(
            f"""
            <div class="rec-card">
                <div class="rec-rank">#{idx + 1} RECOMMENDED · {match_pct:.1f}% MATCH</div>
                <div class="rec-title">{row['Attraction']}</div>
                <div class="rec-meta">📍 {row['AttractionCity']}, {row['AttractionCountry']}</div>
                <div>
                    <span class="rec-badge">🏷️ {row['AttractionType']}</span>
                    <span class="rec-badge">⭐ {row['AvgRating']:.2f} / 5.0 Avg Rating</span>
                    <span class="rec-badge">👥 {int(row['VisitCount']):,} Visitor Reviews</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# -------------------------------------------------------------------------
# PAGE 5: MODEL BENCHMARKS
# -------------------------------------------------------------------------
elif page == "📈 Model Benchmarks":
    render_hero(
        "MODEL EVALUATION & DIAGNOSTICS",
        "Machine Learning Performance Leaderboard",
        "Side-by-side comparison of Random Forest, XGBoost, and LightGBM across Regression and Classification objectives.",
    )

    if metrics:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown('<div class="section-header">Regression Models (Rating Prediction)</div>', unsafe_allow_html=True)
            reg_df = pd.DataFrame(metrics.get("regression", {})).T.reset_index().rename(columns={"index": "Model"})
            st.dataframe(reg_df, use_container_width=True, hide_index=True)
            fig_reg = px.bar(
                reg_df.melt(id_vars="Model", value_vars=["RMSE", "MAE"]),
                x="Model",
                y="value",
                color="variable",
                barmode="group",
                text_auto=".3f",
                color_discrete_sequence=["#38BDF8", "#2DD4BF"],
            )
            st.plotly_chart(style_plotly(fig_reg, 330), use_container_width=True)

        with c2:
            st.markdown('<div class="section-header">Classification Models (Visit Mode)</div>', unsafe_allow_html=True)
            clf_df = pd.DataFrame(metrics.get("classification", {})).T.reset_index().rename(columns={"index": "Model"})
            st.dataframe(clf_df, use_container_width=True, hide_index=True)
            fig_clf = px.bar(
                clf_df.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1_Weighted"]),
                x="Model",
                y="value",
                color="variable",
                barmode="group",
                text_auto=".3f",
                color_discrete_sequence=PALETTE,
            )
            st.plotly_chart(style_plotly(fig_clf, 330), use_container_width=True)

        st.markdown('<div class="section-header">Recommendation Matrix Diagnostics</div>', unsafe_allow_html=True)
        rec_m = metrics.get("recommendation", {})
        rc1, rc2, rc3 = st.columns(3)
        render_kpi(rc1, "SVD Reconstruction RMSE", f"{rec_m.get('SVD_Reconstruction_RMSE', 'N/A')}", "Latent factor error (1–5 scale)", "#38BDF8")
        render_kpi(rc2, "Indexed Travelers", f"{rec_m.get('Num_Users', 0):,}", "Collaborative matrix rows", "#2DD4BF")
        render_kpi(rc3, "Indexed Attractions", f"{rec_m.get('Num_Items', 0):,}", "Hybrid CF + TF-IDF columns", "#818CF8")