import io
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Customer Analytics Dashboard",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at 15% 0%, rgba(124, 92, 255, 0.16), transparent 30%),
            radial-gradient(circle at 85% 0%, rgba(0, 196, 180, 0.10), transparent 25%),
            #0b1020;
        color: #f5f7fb;
    }

    [data-testid="stSidebar"] {
        background: #0f1628;
        border-right: 1px solid rgba(255,255,255,0.08);
    }

    [data-testid="stSidebar"] * {
        color: #e8ecf5;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }

    .hero {
        padding: 1.6rem 1.8rem;
        border-radius: 24px;
        background:
            linear-gradient(135deg, rgba(124,92,255,0.26), rgba(0,196,180,0.08)),
            rgba(18, 26, 45, 0.90);
        border: 1px solid rgba(255,255,255,0.10);
        box-shadow: 0 18px 45px rgba(0,0,0,0.20);
        margin-bottom: 1.4rem;
    }

    .hero h1 {
        margin: 0;
        font-size: 2.35rem;
        letter-spacing: -0.03em;
        color: #ffffff;
    }

    .hero p {
        margin: 0.55rem 0 0;
        color: #b8c1d8;
        font-size: 1rem;
    }

    .section-title {
        margin-top: 1.4rem;
        margin-bottom: 0.25rem;
        font-size: 1.35rem;
        font-weight: 750;
        color: #ffffff;
    }

    .section-subtitle {
        color: #98a5c0;
        margin-bottom: 0.9rem;
    }

    .metric-card {
        padding: 1rem 1.1rem;
        min-height: 118px;
        border-radius: 18px;
        background: rgba(20, 29, 50, 0.92);
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: 0 12px 30px rgba(0,0,0,0.15);
    }

    .metric-label {
        color: #94a2bf;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 700;
    }

    .metric-value {
        color: #ffffff;
        font-size: 1.75rem;
        font-weight: 800;
        margin-top: 0.35rem;
    }

    .metric-note {
        color: #8d9ab5;
        font-size: 0.76rem;
        margin-top: 0.25rem;
    }

    .insight-card {
        padding: 1.15rem 1.25rem;
        border-radius: 18px;
        background: rgba(20, 29, 50, 0.88);
        border: 1px solid rgba(255,255,255,0.08);
        margin: 0.5rem 0;
    }

    .insight-card h4 {
        margin: 0 0 0.4rem;
        color: #ffffff;
    }

    .insight-card p {
        margin: 0;
        color: #bdc6d9;
        line-height: 1.6;
    }

    .badge {
        display: inline-block;
        padding: 0.25rem 0.55rem;
        border-radius: 999px;
        background: rgba(124,92,255,0.16);
        color: #cfc5ff;
        border: 1px solid rgba(124,92,255,0.30);
        font-size: 0.75rem;
        font-weight: 700;
    }

    .small-note {
        color: #8e9ab3;
        font-size: 0.82rem;
        line-height: 1.5;
    }

    .stDownloadButton button {
        border-radius: 10px;
    }

    div[data-testid="stDataFrame"] {
        border-radius: 14px;
        overflow: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# HELPERS
# ============================================================
REQUIRED_COLUMNS = ["Member_number", "Date", "itemDescription"]
FEATURES = ["Frequency", "Total_Items", "Product_Diversity", "Recency"]


def fmt_number(value) -> str:
    if pd.isna(value):
        return "-"
    return f"{int(round(value)):,}"


def fmt_decimal(value, digits=2) -> str:
    if pd.isna(value):
        return "-"
    return f"{value:,.{digits}f}"


def metric_card(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def insight_card(title: str, text: str) -> None:
    st.markdown(
        f"""
        <div class="insight-card">
            <h4>{title}</h4>
            <p>{text}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def rule_to_text(value) -> str:
    if isinstance(value, (set, frozenset)):
        return ", ".join(sorted(map(str, value)))
    if isinstance(value, list):
        return ", ".join(map(str, value))
    return str(value)


def build_baskets(df: pd.DataFrame) -> pd.DataFrame:
    basket = (
        df.groupby(["Member_number", "Date"])["itemDescription"]
        .apply(list)
        .reset_index(name="Items")
    )
    return basket


def basket_to_onehot(basket_data: pd.DataFrame) -> pd.DataFrame:
    transactions = basket_data["Items"].tolist()
    if not transactions:
        return pd.DataFrame()

    encoder = TransactionEncoder()
    encoded = encoder.fit(transactions).transform(transactions)
    return pd.DataFrame(encoded, columns=encoder.columns_)


def run_clustering(
    customer_features: pd.DataFrame,
    selected_k: int,
) -> Tuple[pd.DataFrame, StandardScaler, KMeans, float, pd.DataFrame, List[float], List[float]]:
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(customer_features[FEATURES])

    k_range = range(2, 11)
    inertia_values = []
    silhouette_values = []

    for k in k_range:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(x_scaled)
        inertia_values.append(model.inertia_)
        silhouette_values.append(silhouette_score(x_scaled, labels))

    final_model = KMeans(n_clusters=selected_k, random_state=42, n_init=10)
    result = customer_features.copy()
    result["Cluster"] = final_model.fit_predict(x_scaled)

    selected_silhouette = silhouette_score(x_scaled, result["Cluster"])

    profile = (
        result.groupby("Cluster")[FEATURES]
        .mean()
        .round(2)
    )
    cluster_size = (
        result["Cluster"]
        .value_counts()
        .sort_index()
        .rename("Customer_Count")
    )
    profile = profile.join(cluster_size)

    return (
        result,
        scaler,
        final_model,
        selected_silhouette,
        profile,
        inertia_values,
        silhouette_values,
    )


@st.cache_data(show_spinner=False)
def analyze_dataset(
    raw_df: pd.DataFrame,
    selected_k: int,
    min_support: float,
    min_confidence: float,
):
    df = raw_df.copy()

    # Basic preprocessing, following the notebook logic.
    df["Member_number"] = df["Member_number"].astype(str).str.strip()
    df["itemDescription"] = df["itemDescription"].astype(str).str.strip()
    df["Date"] = pd.to_datetime(
        df["Date"],
        dayfirst=True,
        errors="coerce",
    )

    invalid_dates = int(df["Date"].isna().sum())
    df = df.dropna(subset=["Date"]).copy()

    df["Basket_ID"] = (
        df["Member_number"]
        + "_"
        + df["Date"].dt.strftime("%Y-%m-%d")
    )

    reference_date = df["Date"].max()

    frequency = (
        df.groupby("Member_number")["Basket_ID"]
        .nunique()
        .reset_index(name="Frequency")
    )

    total_items = (
        df.groupby("Member_number")
        .size()
        .reset_index(name="Total_Items")
    )

    product_diversity = (
        df.groupby("Member_number")["itemDescription"]
        .nunique()
        .reset_index(name="Product_Diversity")
    )

    last_purchase = (
        df.groupby("Member_number")["Date"]
        .max()
        .reset_index(name="Last_Purchase")
    )
    last_purchase["Recency"] = (
        reference_date - last_purchase["Last_Purchase"]
    ).dt.days

    customer_features = (
        frequency
        .merge(total_items, on="Member_number")
        .merge(product_diversity, on="Member_number")
        .merge(last_purchase[["Member_number", "Recency"]], on="Member_number")
    )

    (
        customer_features,
        scaler,
        kmeans_model,
        selected_silhouette,
        cluster_profile,
        inertia_values,
        silhouette_values,
    ) = run_clustering(customer_features, selected_k)

    basket = build_baskets(df)
    basket = basket.merge(
        customer_features[["Member_number", "Cluster"]],
        on="Member_number",
        how="left",
    )

    # Association rules by cluster.
    rules_results: Dict[int, pd.DataFrame] = {}
    item_frequency_results: Dict[int, pd.Series] = {}

    for cluster in sorted(basket["Cluster"].dropna().unique()):
        cluster = int(cluster)
        cluster_data = basket[basket["Cluster"] == cluster].copy()
        encoded = basket_to_onehot(cluster_data)

        if encoded.empty:
            rules_results[cluster] = pd.DataFrame()
            item_frequency_results[cluster] = pd.Series(dtype=float)
            continue

        item_frequency_results[cluster] = encoded.sum().sort_values(ascending=False)

        frequent_itemsets = apriori(
            encoded,
            min_support=min_support,
            use_colnames=True,
        )

        if frequent_itemsets.empty:
            rules_results[cluster] = pd.DataFrame()
            continue

        try:
            rules = association_rules(
                frequent_itemsets,
                metric="confidence",
                min_threshold=min_confidence,
            )
        except Exception:
            rules = pd.DataFrame()

        if not rules.empty:
            rules = rules.copy()
            rules["antecedents_text"] = rules["antecedents"].apply(rule_to_text)
            rules["consequents_text"] = rules["consequents"].apply(rule_to_text)
            rules["Rule"] = (
                rules["antecedents_text"]
                + " → "
                + rules["consequents_text"]
            )

        rules_results[cluster] = rules

    cluster_basket_counts = (
        basket.groupby("Cluster")
        .size()
        .rename("Basket_Count")
    )

    final_cluster_profile = (
        customer_features.groupby("Cluster")
        .agg(
            Customer_Count=("Member_number", "count"),
            Avg_Frequency=("Frequency", "mean"),
            Avg_Total_Items=("Total_Items", "mean"),
            Avg_Product_Diversity=("Product_Diversity", "mean"),
            Avg_Recency=("Recency", "mean"),
        )
        .round(2)
        .join(cluster_basket_counts)
        .reset_index()
    )

    return {
        "df": df,
        "customer_features": customer_features,
        "cluster_profile": cluster_profile.reset_index(),
        "final_cluster_profile": final_cluster_profile,
        "basket": basket,
        "rules_results": rules_results,
        "item_frequency_results": item_frequency_results,
        "reference_date": reference_date,
        "invalid_dates": invalid_dates,
        "selected_silhouette": selected_silhouette,
        "inertia_values": inertia_values,
        "silhouette_values": silhouette_values,
        "k_range": list(range(2, 11)),
        "scaler": scaler,
        "kmeans_model": kmeans_model,
    }


def get_cluster_label(cluster_profile: pd.DataFrame, cluster_id: int) -> str:
    row = cluster_profile[cluster_profile["Cluster"] == cluster_id]
    if row.empty:
        return f"Cluster {cluster_id}"

    mean_freq = cluster_profile["Frequency"].mean()
    mean_items = cluster_profile["Total_Items"].mean()
    mean_div = cluster_profile["Product_Diversity"].mean()
    mean_rec = cluster_profile["Recency"].mean()

    r = row.iloc[0]

    score = 0
    score += int(r["Frequency"] > mean_freq)
    score += int(r["Total_Items"] > mean_items)
    score += int(r["Product_Diversity"] > mean_div)
    score += int(r["Recency"] < mean_rec)

    if score >= 3:
        return f"Cluster {cluster_id} — Higher-Activity Customers"
    return f"Cluster {cluster_id} — Lower-Activity Customers"


def make_interpretation(profile: pd.DataFrame, cluster_id: int) -> str:
    row = profile[profile["Cluster"] == cluster_id]
    if row.empty:
        return "Cluster information is unavailable."

    r = row.iloc[0]
    avg_freq = profile["Frequency"].mean()
    avg_items = profile["Total_Items"].mean()
    avg_div = profile["Product_Diversity"].mean()
    avg_rec = profile["Recency"].mean()

    high = []
    if r["Frequency"] > avg_freq:
        high.append("transaction frequency")
    if r["Total_Items"] > avg_items:
        high.append("total items")
    if r["Product_Diversity"] > avg_div:
        high.append("product diversity")

    recent = r["Recency"] < avg_rec

    if len(high) >= 2 and recent:
        return (
            "This cluster shows relatively higher purchasing activity, "
            f"characterized by higher {', '.join(high)} and a lower recency value. "
            "The combination suggests customers who transact more frequently, "
            "purchase more items, and/or explore a wider range of products."
        )

    return (
        "This cluster shows relatively lower purchasing activity compared with "
        "the other segment, based on the customer-level feature profile. "
        "The pattern can be used to distinguish customers with different "
        "transaction frequency, item quantity, product diversity, and recency."
    )


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("## 🛒 Customer Analytics")
    st.caption("K-Means Clustering × Association Rule Mining")

    st.markdown("---")
    page = st.radio(
        "Navigation",
        [
            "🏠 Overview",
            "👥 Customer Segmentation",
            "🛍️ Product Patterns",
            "🔗 Association Rules",
            "💡 Insights",
        ],
    )

    st.markdown("---")
    uploaded_file = st.file_uploader(
        "Upload transaction dataset",
        type=["csv"],
        help="CSV harus memiliki kolom Member_number, Date, dan itemDescription.",
    )

    st.markdown(
        """
        <div class="small-note">
        <b>Expected columns</b><br>
        • Member_number<br>
        • Date<br>
        • itemDescription
        </div>
        """,
        unsafe_allow_html=True,
    )

    if uploaded_file is None:
        st.info("Upload CSV untuk mengaktifkan dashboard.")
        st.stop()

# ============================================================
# LOAD DATA
# ============================================================
try:
    raw_df = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"Dataset tidak dapat dibaca: {exc}")
    st.stop()

missing_columns = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
if missing_columns:
    st.error(
        "Kolom berikut belum tersedia pada dataset: "
        + ", ".join(missing_columns)
    )
    st.stop()

# Sidebar controls
with st.sidebar:
    st.markdown("### ⚙️ Analysis Controls")

    selected_k = st.selectbox(
        "Number of clusters (K)",
        options=list(range(2, 7)),
        index=0,  # K=2 as used in the final notebook analysis
        help="Default K=2 mengikuti hasil Silhouette Score pada notebook.",
    )

    min_support = st.number_input(
        "Minimum support",
        min_value=0.0001,
        max_value=0.5,
        value=0.003,
        step=0.001,
        format="%.4f",
    )

    min_confidence = st.number_input(
        "Minimum confidence",
        min_value=0.01,
        max_value=1.0,
        value=0.10,
        step=0.05,
        format="%.2f",
    )

    st.caption(
        "Default parameter mengikuti analisis notebook: "
        "K=2, support=0.003, confidence=0.10."
    )

with st.spinner("Running customer analytics..."):
    result = analyze_dataset(
        raw_df,
        selected_k,
        float(min_support),
        float(min_confidence),
    )

df = result["df"]
customer_features = result["customer_features"]
cluster_profile = result["cluster_profile"]
final_cluster_profile = result["final_cluster_profile"]
basket = result["basket"]
rules_results = result["rules_results"]
item_frequency_results = result["item_frequency_results"]

# ============================================================
# GLOBAL HEADER
# ============================================================
st.markdown(
    """
    <div class="hero">
        <div class="badge">DATA MINING & VISUALIZATION</div>
        <h1>Customer Analytics Dashboard</h1>
        <p>
            Customer segmentation and market basket analysis using
            K-Means Clustering and Association Rule Mining.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# OVERVIEW
# ============================================================
if page == "🏠 Overview":
    st.markdown('<div class="section-title">Business Overview</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">A quick view of customer, transaction, and product characteristics.</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        metric_card("Customers", fmt_number(customer_features["Member_number"].nunique()), "unique customers")
    with c2:
        metric_card("Baskets", fmt_number(basket.shape[0]), "customer-date transactions")
    with c3:
        metric_card("Products", fmt_number(df["itemDescription"].nunique()), "unique products")
    with c4:
        metric_card("Clusters", str(selected_k), "K-Means segments")
    with c5:
        total_rules = sum(
            len(rules_results.get(c, pd.DataFrame()))
            for c in rules_results
        )
        metric_card("Rules", fmt_number(total_rules), "association rules")

    st.markdown("### 📊 Dataset Snapshot")
    left, right = st.columns([1.1, 1])

    with left:
        st.markdown("#### Customer distribution")
        cluster_counts = (
            customer_features["Cluster"]
            .value_counts()
            .sort_index()
            .reset_index()
        )
        cluster_counts.columns = ["Cluster", "Customers"]
        fig = px.bar(
            cluster_counts,
            x="Cluster",
            y="Customers",
            text="Customers",
            title="Customers by Cluster",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(
            template="plotly_dark",
            height=360,
            margin=dict(l=20, r=20, t=55, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("#### Top products")
        all_product_freq = (
            df["itemDescription"]
            .value_counts()
            .head(10)
            .sort_values()
            .reset_index()
        )
        all_product_freq.columns = ["Product", "Transactions"]
        fig = px.bar(
            all_product_freq,
            x="Transactions",
            y="Product",
            orientation="h",
            title="Top 10 Frequently Recorded Products",
        )
        fig.update_layout(
            template="plotly_dark",
            height=360,
            margin=dict(l=20, r=20, t=55, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 💡 Quick Findings")
    active_cluster = int(
        final_cluster_profile.sort_values(
            ["Avg_Frequency", "Avg_Total_Items", "Avg_Product_Diversity"],
            ascending=False,
        ).iloc[0]["Cluster"]
    )

    insight_card(
        f"Cluster {active_cluster} shows stronger activity",
        make_interpretation(cluster_profile, active_cluster),
    )

    st.markdown(
        f"""
        <div class="insight-card">
            <h4>Clustering quality</h4>
            <p>
                The selected K={selected_k} produces a Silhouette Score of
                <b>{result["selected_silhouette"]:.3f}</b>.
                The notebook's final analysis uses K=2 because it produced the
                highest Silhouette Score among the tested candidates.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ============================================================
# CUSTOMER SEGMENTATION
# ============================================================
elif page == "👥 Customer Segmentation":
    st.markdown('<div class="section-title">Customer Segmentation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Explore customer groups using Frequency, Total Items, Product Diversity, and Recency.</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)

    with c1:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=result["k_range"],
                y=result["inertia_values"],
                mode="lines+markers",
                name="Inertia",
            )
        )
        fig.update_layout(
            title="Elbow Method",
            xaxis_title="Number of Clusters (k)",
            yaxis_title="Inertia",
            template="plotly_dark",
            height=360,
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=result["k_range"],
                y=result["silhouette_values"],
                mode="lines+markers",
                name="Silhouette Score",
            )
        )
        fig.add_vline(
            x=selected_k,
            line_dash="dash",
            annotation_text=f"Selected K={selected_k}",
        )
        fig.update_layout(
            title="Silhouette Score",
            xaxis_title="Number of Clusters (k)",
            yaxis_title="Silhouette Score",
            template="plotly_dark",
            height=360,
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 🧭 Customer Cluster Map")

    pca = PCA(n_components=2, random_state=42)
    x_pca = pca.fit_transform(
        StandardScaler().fit_transform(customer_features[FEATURES])
    )

    pca_df = pd.DataFrame(
        {
            "PC1": x_pca[:, 0],
            "PC2": x_pca[:, 1],
            "Cluster": customer_features["Cluster"].astype(str),
        }
    )

    fig = px.scatter(
        pca_df,
        x="PC1",
        y="PC2",
        color="Cluster",
        hover_data={"Cluster": True},
        title="PCA Visualization of Customer Clusters",
    )
    fig.update_layout(
        template="plotly_dark",
        height=520,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 📋 Cluster Profile")
    display_profile = final_cluster_profile.copy()
    display_profile["Segment"] = display_profile["Cluster"].apply(
        lambda x: get_cluster_label(cluster_profile, int(x))
    )
    display_profile = display_profile[
        [
            "Cluster",
            "Segment",
            "Customer_Count",
            "Basket_Count",
            "Avg_Frequency",
            "Avg_Total_Items",
            "Avg_Product_Diversity",
            "Avg_Recency",
        ]
    ]
    st.dataframe(display_profile, use_container_width=True, hide_index=True)

    st.markdown("### 🔎 Feature Comparison")
    profile_long = cluster_profile.melt(
        id_vars="Cluster",
        value_vars=FEATURES,
        var_name="Feature",
        value_name="Average",
    )
    fig = px.bar(
        profile_long,
        x="Feature",
        y="Average",
        color="Cluster",
        barmode="group",
        title="Average Customer Features by Cluster",
    )
    fig.update_layout(
        template="plotly_dark",
        height=430,
    )
    st.plotly_chart(fig, use_container_width=True)

    for cluster in sorted(customer_features["Cluster"].unique()):
        cluster = int(cluster)
        insight_card(
            get_cluster_label(cluster_profile, cluster),
            make_interpretation(cluster_profile, cluster),
        )

    csv = final_cluster_profile.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Cluster Profile",
        data=csv,
        file_name="cluster_profile.csv",
        mime="text/csv",
    )

# ============================================================
# PRODUCT PATTERNS
# ============================================================
elif page == "🛍️ Product Patterns":
    st.markdown('<div class="section-title">Product Patterns</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Explore frequently recorded products overall or within a selected customer segment.</div>',
        unsafe_allow_html=True,
    )

    cluster_options = ["All Customers"] + [
        f"Cluster {int(c)}" for c in sorted(customer_features["Cluster"].unique())
    ]

    selected_product_cluster = st.selectbox(
        "View products for",
        cluster_options,
    )

    if selected_product_cluster == "All Customers":
        product_df = df["itemDescription"].value_counts().head(15).sort_values().reset_index()
        product_df.columns = ["Product", "Transactions"]
    else:
        selected_cluster_id = int(selected_product_cluster.split()[-1])
        freq_series = item_frequency_results.get(
            selected_cluster_id,
            pd.Series(dtype=float),
        )
        product_df = (
            freq_series.head(15)
            .sort_values()
            .reset_index()
        )
        product_df.columns = ["Product", "Baskets"]

    y_col = product_df.columns[1]

    fig = px.bar(
        product_df,
        x=y_col,
        y="Product",
        orientation="h",
        text=y_col,
        title=f"Top 15 Products — {selected_product_cluster}",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        template="plotly_dark",
        height=580,
        margin=dict(l=20, r=40, t=60, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 🧺 Basket Composition")
    basket_size = basket["Items"].apply(len)
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Avg. items / basket", fmt_decimal(basket_size.mean()), "recorded item lines")
    with c2:
        metric_card("Median items / basket", fmt_decimal(basket_size.median()), "recorded item lines")
    with c3:
        metric_card("Largest basket", fmt_number(basket_size.max()), "recorded item lines")

    st.markdown(
        """
        <div class="small-note">
        Product frequency here follows the notebook's basket representation:
        products are grouped by Member_number and Date, while the item list
        preserves repeated product records.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ============================================================
# ASSOCIATION RULES
# ============================================================
elif page == "🔗 Association Rules":
    st.markdown('<div class="section-title">Association Rules</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Find products that tend to appear together within customer segments.</div>',
        unsafe_allow_html=True,
    )

    cluster_options = [
        "All Clusters"
    ] + [f"Cluster {int(c)}" for c in sorted(rules_results.keys())]

    selected_rule_cluster = st.selectbox(
        "Select cluster",
        cluster_options,
    )

    selected_rules = []
    if selected_rule_cluster == "All Clusters":
        for cluster, rules in rules_results.items():
            if not rules.empty:
                temp = rules.copy()
                temp["Cluster"] = cluster
                selected_rules.append(temp)
        if selected_rules:
            rules_df = pd.concat(selected_rules, ignore_index=True)
        else:
            rules_df = pd.DataFrame()
    else:
        cluster_id = int(selected_rule_cluster.split()[-1])
        rules_df = rules_results.get(cluster_id, pd.DataFrame()).copy()
        if not rules_df.empty:
            rules_df["Cluster"] = cluster_id

    if rules_df.empty:
        st.warning(
            "Tidak ada association rule pada parameter saat ini. "
            "Coba turunkan minimum support atau confidence."
        )
    else:
        positive_rules = rules_df[rules_df["lift"] > 1].copy()

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("Rules", fmt_number(len(rules_df)), "all generated rules")
        with c2:
            metric_card("Positive Lift", fmt_number(len(positive_rules)), "lift > 1")
        with c3:
            metric_card("Max Lift", fmt_decimal(rules_df["lift"].max()), "strongest association")
        with c4:
            metric_card("Avg Confidence", fmt_decimal(rules_df["confidence"].mean()), "average confidence")

        plot_df = positive_rules.copy()
        if plot_df.empty:
            plot_df = rules_df.copy()

        plot_df = plot_df.sort_values("lift", ascending=True).tail(12)

        fig = px.bar(
            plot_df,
            x="lift",
            y="Rule",
            color="confidence",
            orientation="h",
            title="Top Association Rules by Lift",
            hover_data=["support", "confidence", "lift"],
        )
        fig.add_vline(x=1, line_dash="dash")
        fig.update_layout(
            template="plotly_dark",
            height=max(430, 34 * len(plot_df)),
            margin=dict(l=20, r=30, t=60, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

        scatter_df = rules_df.copy()
        fig = px.scatter(
            scatter_df,
            x="support",
            y="confidence",
            size="lift",
            color="Cluster" if "Cluster" in scatter_df.columns else None,
            hover_name="Rule",
            title="Association Rules: Support vs Confidence",
        )
        fig.update_layout(
            template="plotly_dark",
            height=450,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### 📋 Rule Details")
        table_cols = [
            "Cluster",
            "Rule",
            "support",
            "confidence",
            "lift",
        ]
        table_cols = [c for c in table_cols if c in rules_df.columns]

        display_rules = rules_df[table_cols].copy()
        for col in ["support", "confidence", "lift"]:
            if col in display_rules.columns:
                display_rules[col] = display_rules[col].round(4)

        display_rules = display_rules.sort_values(
            "lift",
            ascending=False,
        )
        st.dataframe(
            display_rules.head(50),
            use_container_width=True,
            hide_index=True,
        )

        csv = display_rules.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Association Rules",
            data=csv,
            file_name="association_rules.csv",
            mime="text/csv",
        )

# ============================================================
# INSIGHTS
# ============================================================
elif page == "💡 Insights":
    st.markdown('<div class="section-title">Insights & Interpretation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Automatically generated interpretations based on the selected analysis results.</div>',
        unsafe_allow_html=True,
    )

    for cluster in sorted(customer_features["Cluster"].unique()):
        cluster = int(cluster)
        st.markdown(
            f"### {get_cluster_label(cluster_profile, cluster)}"
        )
        insight_card(
            "Customer profile",
            make_interpretation(cluster_profile, cluster),
        )

    st.markdown("### 🔗 Strongest Association Patterns")

    strongest_rows = []
    for cluster, rules in rules_results.items():
        if rules.empty:
            continue
        positive = rules[rules["lift"] > 1].copy()
        if positive.empty:
            continue
        best = positive.sort_values("lift", ascending=False).head(3)
        strongest_rows.append(
            best[
                [
                    "Rule",
                    "support",
                    "confidence",
                    "lift",
                ]
            ].assign(Cluster=cluster)
        )

    if strongest_rows:
        strongest = pd.concat(strongest_rows, ignore_index=True)
        strongest = strongest.sort_values("lift", ascending=False)

        for _, row in strongest.head(6).iterrows():
            insight_card(
                f"Cluster {int(row['Cluster'])} — {row['Rule']}",
                (
                    f"This rule has support {row['support']:.4f}, confidence "
                    f"{row['confidence']:.4f}, and lift {row['lift']:.2f}. "
                    "Because lift is above 1, the antecedent and consequent "
                    "occur together more often than would be expected under "
                    "independence."
                ),
            )
    else:
        st.info(
            "Belum ada rule dengan lift > 1 pada parameter yang dipilih."
        )

    st.markdown("### ⚠️ Analytical Notes")
    insight_card(
        "Interpretation scope",
        "The dashboard describes patterns found in the transaction data. "
        "Association rules indicate co-occurrence relationships and should "
        "not be interpreted as causal relationships.",
    )
    insight_card(
        "Duplicate records",
        "Following the notebook methodology, duplicate transaction rows are "
        "retained because repeated product records can represent multiple "
        "items recorded within a purchase activity.",
    )

# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.markdown(
    """
    <div class="small-note" style="text-align:center;">
        Customer Analytics Dashboard • K-Means Clustering & Association Rule Mining
    </div>
    """,
    unsafe_allow_html=True,
)
