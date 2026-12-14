from pathlib import Path

import pandas as pd
import streamlit as st

try:
    from pyspark.sql import SparkSession
    from pyspark.ml.classification import RandomForestClassificationModel
    from pyspark.ml.functions import vector_to_array
    from pyspark.ml.feature import VectorAssembler
    from pyspark.sql import functions as F
    PYSPARK_AVAILABLE = True
except ImportError:
    PYSPARK_AVAILABLE = False

# Page configuration
st.set_page_config(
    page_title="NetGuard-BD",
    page_icon="🛡️",
    layout="wide"
)

# =====================================
# LOAD EXPORTED SPARK RESULTS
# =====================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "reports" / "dashboard_data"
FIGURES_DIR = BASE_DIR / "reports" / "figures"
MODEL_PATH = BASE_DIR / "models" / "random_forest_v1"
PREDICTION_AVAILABLE = PYSPARK_AVAILABLE and MODEL_PATH.exists()

@st.cache_data
def load_dashboard_data(
    data_dir: str,
    _file_signatures: tuple[int, int]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_path = Path(data_dir)
    traffic_path = data_path / "traffic_distribution.csv"
    attack_path = data_path / "attack_categories.csv"
    missing_paths = [
        path for path in (traffic_path, attack_path)
        if not path.is_file()
    ]
    if missing_paths:
        missing_files = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(f"Required dashboard data file(s) not found: {missing_files}")

    traffic = pd.read_csv(traffic_path)
    attacks = pd.read_csv(attack_path, encoding="utf-8")
    return traffic, attacks


def file_signature(path: Path) -> int:
    return path.stat().st_mtime_ns if path.is_file() else 0


@st.cache_data
def load_model_metrics(
    data_dir: str,
    file_signatures: tuple[tuple[str, int], ...]
) -> pd.DataFrame:
    data_path = Path(data_dir)
    metric_frames = [
        pd.read_csv(data_path / filename)
        for filename, _signature in file_signatures
        if (data_path / filename).is_file()
    ]
    if not metric_frames:
        return pd.DataFrame()
    return pd.concat(metric_frames, ignore_index=True)


traffic_paths = (
    DATA_DIR / "traffic_distribution.csv",
    DATA_DIR / "attack_categories.csv",
)
traffic_signatures = tuple(file_signature(path) for path in traffic_paths)

try:
    traffic_data, attack_data = load_dashboard_data(
        str(DATA_DIR), traffic_signatures
    )
except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
    st.error(f"Could not load Spark analysis results: {error}")
    st.stop()

metric_filenames = (
    "logistic_regression_metrics.csv",
    "random_forest_metrics.csv",
)
metric_signatures = tuple(
    (filename, file_signature(DATA_DIR / filename))
    for filename in metric_filenames
)
try:
    model_data = load_model_metrics(str(DATA_DIR), metric_signatures)
except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
    st.warning(f"Could not load model metrics: {error}")
    model_data = pd.DataFrame()

st.caption("Spark analysis results loaded")

# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("🛡️ NetGuard-BD")
st.sidebar.subheader("Traffic Analysis")
st.sidebar.write(
    "Explore network traffic and attack categories."
)

# Main title
st.title("🛡️ NetGuard-BD")

# Subtitle
st.subheader("Network Traffic Analysis & Intrusion Detection")

# Introduction
st.write(
    "Welcome to NetGuard-BD, "
    "a Big Data platform for analysing network traffic "
    "and detecting malicious activities using Apache Spark."
)

# =====================================
# PROJECT OVERVIEW
# =====================================

st.header("📊 Dataset Overview")

total_flows = traffic_data["Number of Flows"].sum()
normal_flows = traffic_data.loc[
    traffic_data["Traffic Type"] == "Normal",
    "Number of Flows"
].sum()
attack_flows = traffic_data.loc[
    traffic_data["Traffic Type"] == "Attack",
    "Number of Flows"
].sum()
normal_share = f"{normal_flows / total_flows * 100:.2f}%" if total_flows else "N/A"
attack_share = f"{attack_flows / total_flows * 100:.2f}%" if total_flows else "N/A"

with st.container(horizontal=True):
    st.metric(
        label="Total network flows",
        value=f"{total_flows / 1_000_000:.2f}M",
        border=True,
    )
    st.metric(
        label="Normal traffic",
        value=normal_share,
        border=True,
    )
    st.metric(
        label="Attack traffic",
        value=attack_share,
        border=True,
    )
    st.metric(
        label="Attack categories",
        value=f"{len(attack_data):,}",
        border=True,
    )

st.header("Traffic Distribution")

st.subheader("Normal vs Malicious Traffic")

st.bar_chart(
    traffic_data,
    x="Traffic Type",
    y="Number of Flows",
    color="#3498DB"
)


# =====================================
# ATTACK FILTER
# =====================================

st.sidebar.header("Attack Filter")

selected_attack = st.sidebar.selectbox(
    "Select an attack category:",
    options=["All Attacks"] + attack_data["Attack Type"].tolist()
)

# =====================================
# FILTERED ATTACK ANALYSIS
# =====================================

total_attack_records = int(attack_data["Number of Flows"].sum())

if selected_attack == "All Attacks":
    filtered_data = attack_data
else:
    filtered_data = attack_data[
        attack_data["Attack Type"] == selected_attack
    ]

st.header("Attack analysis", icon=":material/bar_chart:")
st.caption(
    "Explore attack traffic by category. Use the sidebar filter to focus on an attack."
)

with st.container(border=True):
    if selected_attack == "All Attacks":
        st.subheader("All attack categories")

        with st.container(horizontal=True):
            st.metric(
                "Attack records",
                f"{total_attack_records:,}",
                border=True
            )
            st.metric(
                "Attack categories",
                f"{len(filtered_data):,}",
                border=True
            )

        chart_data = filtered_data.sort_values(
            "Number of Flows",
            ascending=True
        )
        st.bar_chart(
            chart_data,
            x="Attack Type",
            y="Number of Flows",
            color="#E74C3C",
            horizontal=True,
            height=440,
            alt="Attack records by category, ordered by frequency"
        )
    else:
        selected_count = int(filtered_data["Number of Flows"].iloc[0])
        selected_share = (
            f"{selected_count / total_attack_records * 100:.2f}%"
            if total_attack_records
            else "N/A"
        )

        st.subheader(selected_attack)

        with st.container(horizontal=True):
            st.metric(
                "Attack records",
                f"{selected_count:,}",
                border=True
            )
            st.metric(
                "Share of attack records",
                selected_share,
                border=True
            )

        st.bar_chart(
            filtered_data,
            x="Attack Type",
            y="Number of Flows",
            color="#E74C3C",
            horizontal=True,
            height=180,
            alt=f"Attack record count for {selected_attack}"
        )

# =====================================
# MACHINE LEARNING PERFORMANCE
# =====================================

st.divider()
st.header("🤖 Machine Learning Performance")

if model_data.empty:
    st.info(
        "No model metrics have been exported yet. Run the Logistic Regression "
        "and/or Random Forest training script to populate this section."
    )
else:
    st.subheader("Model comparison")
    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "PR-AUC",
    ]
    chart_data = model_data.melt(
        id_vars="Model",
        value_vars=metric_columns,
        var_name="Metric",
        value_name="Score",
    )
    st.bar_chart(
        chart_data,
        x="Metric",
        y="Score",
        color="Model",
        stack=False,
        alt="Evaluation metrics for each trained model"
    )

    best_model = model_data.loc[model_data["F1-score"].idxmax()]
    st.subheader("Best performing model")
    with st.container(horizontal=True):
        st.metric("Accuracy", f"{best_model['Accuracy']:.2%}", border=True)
        st.metric("Precision", f"{best_model['Precision']:.2%}", border=True)
        st.metric("Recall", f"{best_model['Recall']:.2%}", border=True)
    st.caption(
        f"{best_model['Model']} leads by F1-score "
        f"({best_model['F1-score']:.2%}) on "
        f"{int(best_model['Test records']):,} test records."
    )

# ML VISUALISATIONS
st.divider()
st.header("📊 Model Insights")

FIGURES_DIR = BASE_DIR / "reports" / "figures"

col1, col2 = st.columns(2)

confusion_matrix_path = (
    FIGURES_DIR / "random_forest_confusion_matrix.png"
)

feature_importance_path = (
    FIGURES_DIR / "random_forest_feature_importance.png"
)

with col1:
    st.subheader("Confusion Matrix")

    if confusion_matrix_path.exists():
        st.image(
            str(confusion_matrix_path),
            caption="Random Forest Confusion Matrix",
            width="stretch"
        )
    else:
        st.warning("Confusion matrix image not found.")

with col2:
    st.subheader("Feature Importance")

    if feature_importance_path.exists():
        st.image(
            str(feature_importance_path),
            caption="Top 10 Important Features",
            width="stretch"
        )
    else:
        st.warning("Feature importance image not found.")

# METHODOLOGY AND LIMITATIONS
st.divider()
st.header("📚 Methodology and Limitations")

st.subheader("Methodology")

st.markdown("""
- **Dataset:** CIC-IDS2017.
- **Big Data processing:** Apache Spark and PySpark.
- **Data analysis:** Spark DataFrames and Spark SQL.
- **Machine Learning:** Spark MLlib.
- **Classification:** BENIGN vs ATTACK.
- **Models:** Logistic Regression and Random Forest.
- **Data splitting:** Group-aware 80/20 train-test split.
""")

st.subheader("Important Results")

st.markdown("""
- Random Forest achieved an F1-score of **97.76%**.
- Attack detection recall reached **95.85%**.
- Packet-size characteristics were among the most important features.
""")

st.subheader("Limitations")

st.warning("""
The available MachineLearningCVE CSV files do not contain an explicit
Protocol column. Therefore, protocol distribution cannot be reliably
calculated from these files alone.

The classification results are specific to the CIC-IDS2017 dataset
and our experimental split. They do not guarantee equivalent
performance on real-world network traffic.
""")


@st.cache_resource
def load_prediction_resources():
    spark = (
        SparkSession.builder
        .appName("NetGuard-BD-Dashboard")
        .master("local[2]")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    # Load the saved Random Forest
    model = RandomForestClassificationModel.load(
        str(MODEL_PATH)
    )

    # Recover the exact feature order used during training
    test_path = BASE_DIR / "data" / "processed" / "ml_test_v1"
    test_df = spark.read.parquet(str(test_path))

    metadata = test_df.schema["features"].metadata
    attributes = metadata.get("ml_attr", {}).get("attrs", {})

    feature_attributes = [
        attribute
        for group in attributes.values()
        for attribute in group
    ]

    feature_names = [
        attribute["name"]
        for attribute in sorted(
            feature_attributes,
            key=lambda attribute: attribute["idx"]
        )
    ]

    return spark, model, feature_names


# ==========================================
# LIVE MODEL TESTING
# ==========================================

st.divider()
st.header("🧪 Live Model Testing")

if not PREDICTION_AVAILABLE:
    st.info(
        "Live prediction runs locally with Apache Spark and the trained "
        "Random Forest model (models/random_forest_v1), which are not part "
        "of this cloud deployment. All results above are the real Spark / "
        "Spark MLlib outputs exported from the full pipeline. "
        "Clone the repository and run `streamlit run dashboard/app.py` "
        "to test the model on your own traffic CSV."
    )
    st.stop()

st.write(
    "Upload a network traffic CSV file to classify "
    "flows as Normal or Attack using the trained Random Forest model."
)

uploaded_file = st.file_uploader(
    "Upload network traffic CSV",
    type=["csv"],
    help="Upload a CSV containing the 77 numerical features used during training."
)

if uploaded_file is not None:
    uploaded_data = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Dataset")
    st.write(f"Number of records: {len(uploaded_data):,}")
    st.dataframe(
        uploaded_data,
        width="stretch",
        height=400,
        alt="All uploaded network traffic records"
    )

    st.success("CSV uploaded successfully!")

    st.subheader("Random Forest Predictions")

    if st.button("🚀 Analyze Network Traffic", type="primary"):
        prediction_status = st.status(
            "Analyzing network traffic...",
            type="compact"
        )

        try:
            spark, model, feature_names = load_prediction_resources()

            missing_columns = [
                col for col in feature_names
                if col not in uploaded_data.columns
            ]

            if missing_columns:
                prediction_status.update(
                    label="Required features are missing",
                    state="error"
                )
                st.error(
                    f"Missing {len(missing_columns)} required features: "
                    f"{missing_columns[:5]}"
                )
            else:
                feature_data = uploaded_data[
                    feature_names
                ].copy()

                for col in feature_names:
                    feature_data[col] = pd.to_numeric(
                        feature_data[col],
                        errors="coerce"
                    )

                if "target" in uploaded_data.columns:
                    feature_data["target"] = uploaded_data["target"]

                spark_df = spark.createDataFrame(feature_data)

                for col in feature_names:
                    spark_df = spark_df.withColumn(
                        col, F.col(col).cast("double")
                    )

                imputation_means = {
                    "Flow Bytes/s_imputed": 1517793.3245473674,
                    "Flow Packets/s_imputed": 69888.7022965441
                }

                for col, mean_value in imputation_means.items():
                    spark_df = spark_df.withColumn(
                        col,
                        F.when(
                            F.col(col).isNull() | F.isnan(F.col(col)),
                            F.lit(mean_value)
                        ).otherwise(F.col(col))
                    )

                invalid_columns = []

                for col in feature_names:
                    invalid_count = spark_df.filter(
                        F.col(col).isNull() | F.isnan(F.col(col))
                    ).limit(1).count()

                    if invalid_count:
                        invalid_columns.append(col)

                if invalid_columns:
                    prediction_status.update(
                        label="Invalid feature values found",
                        state="error"
                    )
                    st.error(
                        "Invalid or missing values in: "
                        + ", ".join(invalid_columns[:10])
                    )
                else:
                    assembler = VectorAssembler(
                        inputCols=feature_names,
                        outputCol="features"
                    )

                    assembled_df = assembler.transform(spark_df)
                    predictions = model.transform(assembled_df)

                    results = (
                        predictions
                        .withColumn(
                            "Predicted Label",
                            F.when(
                                F.col("prediction") == 0.0,
                                "Normal"
                            ).otherwise("Attack")
                        )
                        .withColumn(
                            "Attack Probability (%)",
                            F.round(
                                vector_to_array("probability")[1] * 100,
                                2
                            )
                        )
                    )

                    if "target" in uploaded_data.columns:
                        results = (
                            results
                            .withColumn(
                                "Actual Label",
                                F.when(
                                    F.col("target") == 0.0,
                                    "Normal"
                                ).otherwise("Attack")
                            )
                            .withColumn(
                                "Result",
                                F.when(
                                    F.col("target") == F.col("prediction"),
                                    "Correct"
                                ).otherwise("Incorrect")
                            )
                        )

                    display_columns = [
                        "Predicted Label",
                        "Attack Probability (%)"
                    ]

                    if "target" in uploaded_data.columns:
                        display_columns += [
                            "Actual Label", "Result"
                        ]

                    result_pdf = (
                        results.select(*display_columns).toPandas()
                    )

                    prediction_status.update(
                        label="Prediction complete",
                        state="complete"
                    )
                    st.success("Predictions generated successfully!")
                    st.dataframe(
                        result_pdf,
                        width="stretch"
                    )

                    st.subheader("Prediction Distribution")
                    prediction_counts = result_pdf[
                        "Predicted Label"
                    ].value_counts()
                    st.bar_chart(
                        prediction_counts,
                        alt="Number of predicted Normal and Attack flows"
                    )

                    attack_count = (
                        result_pdf["Predicted Label"] == "Attack"
                    ).sum()
                    normal_count = (
                        result_pdf["Predicted Label"] == "Normal"
                    ).sum()

                    col1, col2 = st.columns(2)
                    col1.metric("Normal Flows", int(normal_count))
                    col2.metric("Attack Flows", int(attack_count))

                    if "Result" in result_pdf.columns:
                        correct = (
                            result_pdf["Result"] == "Correct"
                        ).sum()

                        st.metric(
                            "Correct Predictions",
                            f"{correct}/{len(result_pdf)}"
                        )

                    if "Actual Label" in result_pdf.columns:
                        st.subheader("Confusion Matrix")

                        from sklearn.metrics import confusion_matrix
                        import matplotlib.pyplot as plt
                        import seaborn as sns

                        cm = confusion_matrix(
                            result_pdf["Actual Label"],
                            result_pdf["Predicted Label"],
                            labels=["Normal", "Attack"]
                        )

                        fig, ax = plt.subplots(figsize=(6, 4))

                        sns.heatmap(
                            cm,
                            annot=True,
                            fmt="d",
                            cmap="Blues",
                            xticklabels=["Normal", "Attack"],
                            yticklabels=["Normal", "Attack"],
                            ax=ax
                        )

                        ax.set_xlabel("Predicted Label")
                        ax.set_ylabel("Actual Label")
                        ax.set_title("Random Forest Confusion Matrix")

                        st.pyplot(fig)
                        plt.close(fig)

        except Exception as error:
            prediction_status.update(
                label="Prediction failed",
                state="error"
            )
            st.error(f"Prediction failed: {error}")
