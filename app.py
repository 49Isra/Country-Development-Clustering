import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Global Development Clustering Analysis",
    page_icon="🌍",
    layout="wide",
)

# --------------------------------------------------
# CUSTOM STYLE
# --------------------------------------------------
st.markdown(
    """
    <style>
    .main-title {
        font-size: 38px;
        font-weight: 700;
        color: #173B57;
        margin-bottom: 4px;
    }

    .subtitle {
        font-size: 17px;
        color: #5B6770;
        margin-bottom: 25px;
    }

    .cluster-box {
        background: #193B57;
        padding: 22px 25px;
        border-radius: 12px;
        margin: 12px 0;
        border: 1px solid #285777;
    }

    .cluster-box h3, .cluster-box h4 {
        color: #4DA3FF !important;
        margin: 0 0 10px 0;
        font-weight: 700;
    }

    .cluster-box p {
        color: #FFFFFF !important;
        font-size: 15px;
        line-height: 1.6;
        margin: 0;
    }

    .prediction-box {
        background: #174D35;
        color: #FFFFFF !important;
        padding: 18px 22px;
        border-radius: 10px;
        font-size: 22px;
        font-weight: 700;
        margin: 15px 0 20px 0;
        border: 1px solid #2D7A56;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# TITLE
# --------------------------------------------------
st.markdown(
    '<div class="main-title">🌍 Global Development Clustering Analysis</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtitle">Exploratory Data Analysis, K-Means Clustering and Country Cluster Prediction</div>',
    unsafe_allow_html=True,
)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.title("🌍 Navigation")
page = st.sidebar.radio(
    "Go to",
    [
        "📊 EDA Dashboard",
        "🤖 Clustering Analysis",
        "🔮 Country Prediction",
        "📋 Final Results",
    ],
)

st.sidebar.markdown("---")
st.sidebar.subheader("📁 Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload your CSV or Excel Dataset",
    type=["csv", "xlsx"],
)

# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------
def clean_numeric_columns(data):
    """Convert numeric-looking object columns to numeric values."""
    data = data.copy()

    for col in data.columns:
        if data[col].dtype == "object":
            cleaned = (
                data[col]
                .astype(str)
                .str.replace(",", "", regex=False)
                .str.replace("$", "", regex=False)
                .str.replace("€", "", regex=False)
                .str.replace("£", "", regex=False)
                .str.replace("%", "", regex=False)
                .str.strip()
            )
            converted = pd.to_numeric(cleaned, errors="coerce")

            # Convert only when the column has enough numeric-looking values.
            if converted.notna().sum() > 0:
                data[col] = converted

    return data


def get_cluster_features(data):
    """Select numerical features used by the deployed K-Means model."""
    numeric = data.select_dtypes(include=np.number).copy()

    numeric = numeric.drop(
        columns=["Number of Records", "Ease of Business"],
        errors="ignore",
    )
    numeric = numeric.dropna(axis=1, how="all")
    return numeric


def prepare_model_data(data):
    """Apply median imputation and standardization."""
    numerical_df = get_cluster_features(data)

    if numerical_df.shape[1] == 0:
        raise ValueError("No usable numerical features were found in the dataset.")

    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(numerical_df)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    return numerical_df, X_imputed, X_scaled, imputer, scaler


def safe_metric(metric_function, X, labels):
    try:
        if len(np.unique(labels)) < 2:
            return np.nan
        return metric_function(X, labels)
    except Exception:
        return np.nan


def make_heatmap(corr):
    """Create a compact, presentation-ready correlation heatmap."""

    # Short labels keep the 22-feature heatmap readable in Streamlit.
    short_names = {
        "Birth Rate": "Birth Rate",
        "Business Tax Rate": "Tax Rate",
        "CO2 Emissions": "CO₂",
        "Days to Start Business": "Start Business",
        "Energy Usage": "Energy",
        "GDP": "GDP",
        "Health Exp % GDP": "Health % GDP",
        "Health Exp/Capita": "Health/Capita",
        "Hours to do Tax": "Tax Hours",
        "Infant Mortality Rate": "Infant Mortality",
        "Internet Usage": "Internet",
        "Lending Interest": "Lending Interest",
        "Life Expectancy Female": "Life Exp. Female",
        "Life Expectancy Male": "Life Exp. Male",
        "Mobile Phone Usage": "Mobile Usage",
        "Population 0-14": "Pop. 0–14",
        "Population 15-64": "Pop. 15–64",
        "Population 65+": "Pop. 65+",
        "Population Total": "Population",
        "Population Urban": "Urban Population",
        "Tourism Inbound": "Tourism Inbound",
        "Tourism Outbound": "Tourism Outbound",
    }

    labels = [short_names.get(c, c) for c in corr.columns]
    n = len(labels)

    fig, ax = plt.subplots(figsize=(13, 10), dpi=120)

    im = ax.imshow(
        corr.values,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        aspect="equal",
        interpolation="nearest"
    )

    # Clean cell boundaries.
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.6, alpha=0.65)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))

    # Vertical x-labels avoid the overlap seen in the current version.
    ax.set_xticklabels(labels, rotation=90, ha="center", va="top", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)

    ax.tick_params(axis="x", pad=8, length=0)
    ax.tick_params(axis="y", pad=6, length=0)

    ax.set_title(
        "Correlation Heatmap",
        fontsize=16,
        fontweight="bold",
        pad=18
    )

    # Colorbar with simple readable formatting.
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.035)
    cbar.set_label("Correlation", fontsize=10)
    cbar.ax.tick_params(labelsize=8)

    # Remove unnecessary outer frame.
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.subplots_adjust(left=0.20, right=0.91, bottom=0.25, top=0.90)
    return fig


def development_score(profile):
    """Create a relative score used only to describe cluster profiles."""
    score = pd.Series(0.0, index=profile.index)

    positive = [
        "GDP",
        "Health Exp/Capita",
        "Internet Usage",
        "Life Expectancy Female",
        "Life Expectancy Male",
        "Population 65+",
    ]
    negative = ["Infant Mortality Rate", "Birth Rate"]

    for col in positive:
        if col in profile.columns:
            score += profile[col].rank(pct=True).fillna(0.5)

    for col in negative:
        if col in profile.columns:
            score -= profile[col].rank(pct=True).fillna(0.5)

    return score


def cluster_description(cluster_id, profile):
    """Give a relative, data-driven description of a cluster."""
    if profile.empty or cluster_id not in profile.index:
        return "Development Profile"

    scores = development_score(profile).sort_values()
    rank = list(scores.index).index(cluster_id)
    total = len(scores)

    if total == 2:
        return "Lower Development Profile" if rank == 0 else "Higher Development Profile"

    if rank == 0:
        return "Less Developed Countries"
    if rank == total - 1:
        return "More Developed Countries"
    return "Developing / Intermediate Countries"


# --------------------------------------------------
# NO FILE UPLOADED
# --------------------------------------------------
if uploaded_file is None:
    st.info("👈 Please upload your CSV or Excel dataset from the sidebar to start.")

    st.markdown(
        """
        ### 🌍 About the Project

        This project uses **global development indicators** to group countries
        with similar economic, demographic, health, environmental and development
        characteristics.

        **Workflow:**

        `Dataset → EDA → Preprocessing → K-Means → Evaluation → PCA → Prediction`

        The project studies **K-Means, Agglomerative Clustering, DBSCAN, GMM
        and BIRCH**. The deployed interactive prediction model is **K-Means**.
        """
    )
    st.stop()

# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------
try:
    if uploaded_file.name.lower().endswith(".csv"):
        df_raw = pd.read_csv(uploaded_file)
    else:
        df_raw = pd.read_excel(uploaded_file, engine="openpyxl")
except Exception as exc:
    st.error(f"Unable to read the uploaded file: {exc}")
    st.stop()

# Keep original data for EDA display and cleaned copy for ML.
df = clean_numeric_columns(df_raw)

try:
    numerical_df, X_imputed, X_scaled, imputer, scaler = prepare_model_data(df)
except Exception as exc:
    st.error(f"Unable to prepare the dataset for clustering: {exc}")
    st.stop()

# ==================================================
# PAGE 1 - EDA
# ==================================================
if page == "📊 EDA Dashboard":
    st.header("📊 Exploratory Data Analysis")
    st.write("Explore the dataset before applying clustering.")

    # Overview
    st.subheader("📁 Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📄 Rows", df_raw.shape[0])
    c2.metric("📊 Columns", df_raw.shape[1])
    c3.metric("⚠️ Missing Values", int(df_raw.isnull().sum().sum()))
    c4.metric("🔢 Numeric Features", numerical_df.shape[1])

    st.subheader("🔍 Dataset Preview")
    st.dataframe(df_raw.head(10), use_container_width=True)

    # Data types
    st.subheader("🧾 Data Types")
    dtype_df = pd.DataFrame(
        {
            "Column": df_raw.columns,
            "Data Type": df_raw.dtypes.astype(str).values,
            "Missing Values": df_raw.isnull().sum().values,
        }
    )
    st.dataframe(dtype_df, use_container_width=True)

    # Descriptive statistics
    st.subheader("📈 Descriptive Statistics")
    st.dataframe(numerical_df.describe().T.round(2), use_container_width=True)

    # Missing values
    st.subheader("⚠️ Missing Value Analysis")
    missing = df_raw.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    if len(missing) == 0:
        st.success("✅ No missing values were found.")
    else:
        missing_df = pd.DataFrame(
            {"Column": missing.index, "Missing Values": missing.values}
        )
        st.dataframe(missing_df, use_container_width=True)

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(missing.index, missing.values)
        ax.set_title("Missing Values by Column")
        ax.set_xlabel("Columns")
        ax.set_ylabel("Missing Values")
        ax.tick_params(axis="x", rotation=70)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # Histograms
    st.subheader("📊 Distribution Analysis")
    hist_feature = st.selectbox(
        "Select a feature",
        numerical_df.columns.tolist(),
        key="hist_feature",
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(numerical_df[hist_feature].dropna(), bins=30)
    ax.set_title(f"Distribution of {hist_feature}")
    ax.set_xlabel(hist_feature)
    ax.set_ylabel("Frequency")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Boxplot
    st.subheader("📦 Outlier Analysis")
    box_feature = st.selectbox(
        "Select a feature",
        numerical_df.columns.tolist(),
        key="box_feature",
    )
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.boxplot(numerical_df[box_feature].dropna(), vert=False)
    ax.set_title(f"Boxplot of {box_feature}")
    ax.set_xlabel(box_feature)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Correlation heatmap
    st.subheader("🔥 Correlation Analysis")
    corr = numerical_df.corr(numeric_only=True)
    st.pyplot(make_heatmap(corr), use_container_width=False)
    plt.close("all")

    # Top correlations
    st.subheader("🔗 Top Correlations")
    corr_pairs = (
        corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        .stack()
        .sort_values(key=lambda x: x.abs(), ascending=False)
    )

    top_corr = corr_pairs.head(10)
    top_corr_df = pd.DataFrame(
        {
            "Feature Pair": [f"{a} ↔ {b}" for a, b in top_corr.index],
            "Correlation": top_corr.values.round(3),
        }
    )
    st.dataframe(top_corr_df, use_container_width=True)

    # Bivariate plots
    st.subheader("📌 Bivariate Analysis")
    possible_pairs = [
        ("CO2 Emissions", "Energy Usage"),
        ("GDP", "Tourism Inbound"),
        ("Life Expectancy Female", "Infant Mortality Rate"),
    ]
    available_pairs = [
        pair
        for pair in possible_pairs
        if pair[0] in numerical_df.columns and pair[1] in numerical_df.columns
    ]

    if available_pairs:
        pair_names = [f"{a} vs {b}" for a, b in available_pairs]
        selected_pair = st.selectbox("Select a relationship", pair_names)
        x_col, y_col = available_pairs[pair_names.index(selected_pair)]
        plot_df = numerical_df[[x_col, y_col]].dropna()

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(plot_df[x_col], plot_df[y_col], alpha=0.6)
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(f"{x_col} vs {y_col}")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# ==================================================
# PAGE 2 - CLUSTERING
# ==================================================
elif page == "🤖 Clustering Analysis":
    st.header("🤖 K-Means Clustering Analysis")
    st.write("Group countries with similar development characteristics.")

    n_clusters = st.sidebar.slider(
        "Select Number of Clusters (K)",
        min_value=2,
        max_value=10,
        value=3,
        key="cluster_k",
    )

    st.subheader("🔧 Data Preprocessing")
    st.write("• Numerical development features selected")
    st.write("• Number of Records and Ease of Business excluded")
    st.write("• Missing values handled using median imputation")
    st.write("• Features standardized using StandardScaler")

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    df_result = df.copy()
    df_result["Cluster"] = labels

    st.success(f"✅ K-Means clustering completed with {n_clusters} clusters.")

    # Distribution
    st.subheader("📊 Cluster Distribution")
    cluster_counts = pd.Series(labels).value_counts().sort_index()
    cluster_percentages = pd.Series(labels).value_counts(normalize=True).sort_index() * 100

    distribution_df = pd.DataFrame(
        {
            "Cluster": [f"Cluster {x}" for x in cluster_counts.index],
            "Number of Data Points": cluster_counts.values,
            "Percentage": cluster_percentages.values.round(2),
        }
    )

    c1, c2 = st.columns(2)
    with c1:
        st.dataframe(distribution_df, use_container_width=True)
    with c2:
        fig, ax = plt.subplots(figsize=(7, 5))
        bars = ax.bar(
            distribution_df["Cluster"],
            distribution_df["Number of Data Points"],
        )
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Number of Data Points")
        ax.set_title("Cluster Distribution")
        for bar, percentage in zip(bars, distribution_df["Percentage"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{percentage}%",
                ha="center",
                va="bottom",
            )
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # Evaluation
    st.subheader("📈 Model Evaluation")
    sil_score = safe_metric(silhouette_score, X_scaled, labels)
    ch_score = safe_metric(calinski_harabasz_score, X_scaled, labels)
    db_score = safe_metric(davies_bouldin_score, X_scaled, labels)

    c1, c2, c3 = st.columns(3)
    c1.metric("Silhouette Score", f"{sil_score:.4f}" if not np.isnan(sil_score) else "N/A")
    c2.metric("Calinski-Harabasz Score", f"{ch_score:.2f}" if not np.isnan(ch_score) else "N/A")
    c3.metric("Davies-Bouldin Score", f"{db_score:.4f}" if not np.isnan(db_score) else "N/A")

    with st.expander("📖 Understanding the Evaluation Metrics"):
        st.write("🔹 **Silhouette Score:** Higher values indicate better-separated clusters.")
        st.write("🔹 **Calinski-Harabasz Score:** Higher values generally indicate better-defined clusters.")
        st.write("🔹 **Davies-Bouldin Score:** Lower values indicate better separation between clusters.")

    # PCA
    st.subheader("🎨 PCA Cluster Visualization")
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    total_variance = pca.explained_variance_ratio_.sum() * 100

    st.info(f"📊 Total Explained Variance by PCA: {total_variance:.2f}%")

    fig, ax = plt.subplots(figsize=(12, 8))
    colors = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    ]
    for cluster in sorted(np.unique(labels)):
        mask = labels == cluster
        ax.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            s=35,
            alpha=0.7,
            color=colors[int(cluster) % len(colors)],
            label=f"Cluster {cluster}",
        )

    ax.set_title(f"K-Means Cluster Visualization using PCA (K = {n_clusters})", fontsize=16)
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.legend(title="Clusters")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Cluster profile
    st.subheader("📈 Cluster Profile Analysis")
    profile = df_result.groupby("Cluster")[numerical_df.columns].mean().round(2)
    st.dataframe(profile, use_container_width=True)

    # Interpretation
    st.subheader("📊 Cluster Interpretation")
    for cluster_id in sorted(profile.index):
        description = cluster_description(cluster_id, profile)
        st.markdown(
            f"""
            <div class="cluster-box">
                <h4>Cluster {cluster_id} – {description}</h4>
                <p>Countries in this cluster have similar development characteristics
                across the selected indicators.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ==================================================
# PAGE 3 - COUNTRY PREDICTION
# ==================================================
elif page == "🔮 Country Prediction":
    st.header("🌍 Enter Country Details")
    st.write(
        "Enter the development indicators and predict the country's K-Means cluster."
    )

    n_clusters = st.sidebar.slider(
        "Select Number of Clusters (K)",
        min_value=2,
        max_value=10,
        value=3,
        key="prediction_k",
    )

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    df_result = df.copy()
    df_result["Cluster"] = labels
    profile = df_result.groupby("Cluster")[numerical_df.columns].mean().round(2)

    country_name = st.text_input("🌍 Country Name", value="New Country")

    st.subheader("📋 Development Indicators")
    input_values = {}
    input_cols = st.columns(2)

    for i, feature in enumerate(numerical_df.columns):
        values = numerical_df[feature].dropna()
        default_value = float(values.median()) if len(values) else 0.0
        min_value = float(values.min()) if len(values) else -1000000.0
        max_value = float(values.max()) if len(values) else 1000000.0

        if min_value == max_value:
            min_value -= 1
            max_value += 1

        with input_cols[i % 2]:
            input_values[feature] = st.number_input(
                feature,
                min_value=min_value,
                max_value=max_value,
                value=default_value,
                format="%.2f",
                key=f"input_{feature}",
            )

    st.markdown("---")
    predict_button = st.button(
        "🔎 Predict Cluster",
        type="primary",
        use_container_width=True,
    )

    if predict_button:
        input_df = pd.DataFrame([input_values], columns=numerical_df.columns)
        input_imputed = imputer.transform(input_df)
        input_scaled = scaler.transform(input_imputed)
        predicted_cluster = int(kmeans.predict(input_scaled)[0])
        description = cluster_description(predicted_cluster, profile)

        st.markdown(
            f'<div class="prediction-box">🎯 Predicted Cluster: {predicted_cluster}</div>',
            unsafe_allow_html=True,
        )

        st.subheader("📊 Cluster Interpretation")
        st.markdown(
            f"""
            <div class="cluster-box">
                <h3>Cluster {predicted_cluster} – {description}</h3>
                <p><b>{country_name}</b> has been assigned to this cluster because
                its indicators are most similar to the countries represented by
                this K-Means cluster.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("📄 Entered Country Information")
        entered_country = pd.DataFrame([input_values])
        entered_country.insert(0, "Country", country_name)
        entered_country["Predicted Cluster"] = predicted_cluster
        st.dataframe(entered_country, use_container_width=True)

        st.subheader("📈 Predicted Cluster Profile")
        comparison = pd.DataFrame(
            {
                "Indicator": numerical_df.columns,
                "Entered Value": [input_values[col] for col in numerical_df.columns],
                "Cluster Average": [profile.loc[predicted_cluster, col] for col in numerical_df.columns],
            }
        )
        st.dataframe(comparison.round(2), use_container_width=True)

# ==================================================
# PAGE 4 - FINAL RESULTS
# ==================================================
else:
    st.header("📋 Final Clustered Results")

    n_clusters = st.sidebar.slider(
        "Select Number of Clusters (K)",
        min_value=2,
        max_value=10,
        value=3,
        key="results_k",
    )

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    df_result = df.copy()
    df_result["Cluster"] = labels

    country_columns = [
        col
        for col in df_result.columns
        if col.lower() in ["country", "country name", "countries"]
    ]

    if country_columns:
        country_col = country_columns[0]
        st.subheader("🌍 Country-wise Cluster Results")
        country_clusters = df_result[[country_col, "Cluster"]].copy()
        country_clusters["Cluster"] = "Cluster " + country_clusters["Cluster"].astype(str)
        st.dataframe(country_clusters, use_container_width=True)

    st.subheader("📋 Final Clustered Dataset")
    st.dataframe(df_result, use_container_width=True)

    csv = df_result.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Clustered Dataset",
        data=csv,
        file_name="clustered_dataset.csv",
        mime="text/csv",
        use_container_width=True,
    )
