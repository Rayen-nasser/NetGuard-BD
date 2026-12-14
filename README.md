# NetGuard-BD

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://netguard-bd-nnjkr3hmocdk34ivtwdyu7.streamlit.app/)

**▶ Live demo:** https://netguard-bd-nnjkr3hmocdk34ivtwdyu7.streamlit.app/
## Design and Implementation of a Big Data Platform for Network Traffic Analysis and Intrusion Detection Using Apache Spark

**Interim Technical Progress Report**

**Main technologies:** Python, PySpark, Apache Spark, Spark SQL, Spark MLlib, and Streamlit.

---

NetGuard-BD processes CIC-IDS2017 network-flow data with Apache Spark, trains binary
traffic classifiers with Spark MLlib, and presents the analysis in a Streamlit
dashboard. This README starts with setup and run instructions, followed by the
project's technical progress report.

## Quick start

### Requirements

- Python 3.10.
- Java available on `PATH` for PySpark 3.5.6.
- CIC-IDS2017 `MachineLearningCVE` CSV files to regenerate the analysis and models.

Create an environment and install the Python dependencies from the repository root:

```bash
conda create -n netguard python=3.10
conda activate netguard
pip install -r requirements.txt
```

Alternatively, use a Python 3.10 virtual environment:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, `setup.ps1` configures PySpark for an existing Anaconda environment at
`%USERPROFILE%\anaconda3\envs\py310`. Install the requirements into that environment
before running the script. It does not create the environment or install packages.

### Dataset location

Place the eight CIC-IDS2017 `MachineLearningCVE` CSV files in:

```text
~/datasets/MachineLearningCVE/
```

The main preprocessing script, `src/preprocessing/04_profile_data.py`, reads CSV
files from this directory and writes the cleaned Parquet dataset under
`data/processed/`. Raw and processed data are excluded from Git because of their
size.

Some ingestion scripts (`src/ingestion/02_inspect_dataset.py`,
`src/ingestion/02_inspect_headers.py`, and `src/ingestion/03_load_dataset.py`) still
contain machine-specific Windows paths. Update their path variables before running
them on another machine; they are not required for the main pipeline below.

### Run the pipeline

Run commands from the repository root, in order:

```bash
python src/preprocessing/04_profile_data.py
python src/analytics/05_spark_sql_analysis.py
python src/ml/03_clean_ml_data.py
python src/ml/04_split_dataset.py
python src/ml/05_train_logistic_regression.py
python src/ml/06_train_random_forest.py
python src/analytics/export_dashboard_data.py
```

The first command creates `data/processed/cic_ids2017_cleaned_v3/`. The ML cleaning
and split stages create `ml_dataset_v1/`, `ml_train_v1/`, and `ml_test_v1/` beneath
`data/processed/`. The training scripts write the latest model scores and test-set
sizes to `reports/dashboard_data/logistic_regression_metrics.csv` and
`reports/dashboard_data/random_forest_metrics.csv`. The export script generates the
traffic and attack-category summaries used by the dashboard.

The Random Forest training script also saves the trained model under
`models/random_forest_v1/`. To test the saved model on 10 representative records,
export the sample and run the saved-model test:

```bash
python src/ml/09_export_test_sample.py
python src/ml/08_test_random_forest.py
```

`src/ml/01_prepare_ml_data.py` and `src/ml/02_inspect_ml_data.py` are optional data
inspection steps. `src/ml/07_visualize_results.py` writes the Random Forest figures
under `reports/figures/`; its plotted values are currently defined in the script and
should be updated if the model results change.

Run the standalone Spark smoke demo with `python tests/spark_smoke_demo.py`.

### Run the dashboard

```bash
streamlit run dashboard/app.py
```

The app reads the CSVs in `reports/dashboard_data/` and the images in
`reports/figures/`. These small report artifacts are tracked in Git, so the dashboard
can be opened without downloading the raw dataset or rerunning Spark. To refresh the
model comparison after training, rerun the training scripts and refresh the app.

The dashboard also provides live model testing. Upload a CSV containing the 77
numeric feature columns used during Random Forest training, then select
**Analyze Network Traffic** to generate Normal/Attack predictions and attack
probabilities. If the CSV includes a `target` column with `0.0` for normal traffic
and `1.0` for attack traffic, the dashboard also reports actual labels, prediction
results, a result count, and a confusion matrix.

Live testing requires the trained model in `models/random_forest_v1/` and the
processed test data in `data/processed/ml_test_v1/` because the app reads feature
metadata from the test dataset. Missing required features or invalid values are
reported in the dashboard. Java and PySpark must therefore remain available when
running the app.

## Repository map

```text
NetGuard-BD/
├── dashboard/app.py                 Streamlit dashboard
├── data/                             Local raw and generated datasets
├── models/                           Saved Spark MLlib models
├── reports/
│   ├── dashboard_data/               CSV summaries and model metrics
│   └── figures/                      Model visualizations
├── src/
│   ├── analytics/                    Spark SQL and dashboard exports
│   ├── ingestion/                    Raw dataset inspection and loading
│   ├── ml/                           ML preparation, training, and plots
│   └── preprocessing/                Dataset profiling and cleaning
├── tests/                            Smoke demo and automated tests
├── requirements.txt
└── setup.ps1                         Windows PySpark environment setup
```

# 1. Introduction

The continuous development of information systems and computer networks generates increasingly large volumes of data. Analyzing this data makes it possible to identify unusual behaviors and potentially malicious activities.

In this context, this project aims to design and develop a Big Data platform for network traffic analysis and intrusion detection using the CIC-IDS2017 dataset.

The proposed solution is mainly based on Apache Spark, which provides efficient data processing and analysis capabilities through Spark DataFrames, Spark SQL, and Spark MLlib.

**Project objectives:**
- Load and process large volumes of network traffic data using Apache Spark.
- Clean and prepare the dataset.
- Analyze the distribution of normal and malicious traffic.
- Identify the most frequent attack categories.
- Analyze network flow characteristics and detect unusual behaviors.
- Develop and compare classification models using Spark MLlib.
- Present the results through an interactive dashboard.

# 2. Architecture and Technical Environment

## 2.1 General Architecture

The NetGuard-BD platform is organized into several complementary processing stages:

1. **Data ingestion:** Loading CIC-IDS2017 CSV files using PySpark.
2. **Data preprocessing:** Cleaning data, converting data types, handling invalid values, and preparing features.
3. **Data storage:** Saving processed data in Parquet format.
4. **Data analysis:** Using Spark SQL to perform aggregations and statistical analysis.
5. **Machine Learning:** Preparing features, training models, and evaluating their performance using Spark MLlib.
6. **Visualization:** Presenting analysis results through an interactive Streamlit application.

## 2.2 Technical Environment

| Component | Technology |
|---|---|
| Development system | Windows 11 with WSL2 Ubuntu |
| Programming language | Python 3.10 |
| Big Data framework | Apache Spark 3.5.6 |
| Spark API | PySpark |
| Data analysis | Spark DataFrames and Spark SQL |
| Machine Learning | Spark MLlib |
| Storage format | Parquet |
| Visualization | Streamlit, Pandas, Matplotlib |
| Development environment | Visual Studio Code |

## 2.3 Project Structure

The project follows a modular structure to separate the different processing stages.

```text
NetGuard-BD/
├── dashboard/app.py
├── data/                         # Local raw and generated datasets
├── models/                       # Saved Spark MLlib models
├── reports/
│   ├── dashboard_data/           # CSV summaries and model metrics
│   └── figures/                  # Model visualizations
├── src/
│   ├── analytics/                # Spark SQL and dashboard exports
│   ├── ingestion/                # Raw dataset inspection and loading
│   ├── ml/                       # ML data prep, training, and visualization
│   └── preprocessing/            # Dataset profiling and cleaning
├── tests/                        # Smoke demo and automated tests
├── requirements.txt
└── setup.ps1
```

This organization improves code readability, maintainability, and reusability. It also separates data processing, analysis, Machine Learning, and visualization.

# 3. Dataset Presentation

## 3.1 Dataset Source

This project uses the **CIC-IDS2017 dataset**, developed by the Canadian Institute for Cybersecurity.

The dataset contains network traffic flows representing both normal activities and different types of malicious behavior. It includes several attack categories, such as DoS, DDoS, PortScan, Bot, and Web attacks.

For the current implementation, we used the `MachineLearningCVE` directory, which contains eight CSV files.

## 3.2 Dataset Characteristics

After loading the dataset with Apache Spark, the following characteristics were obtained:

| Characteristic | Value |
|---|---:|
| Number of CSV files | 8 |
| Total number of records | 2,830,743 |
| Original number of columns | 79 |
| Number of columns after adding provenance | 80 |
| Approximate initial size | 844 MB |
| Original format | CSV |

An additional column named `source_file` was created to preserve the original filename associated with each record.

The dataset contains several types of network flow attributes, including:

- Source and destination ports.
- Flow duration.
- Number of forward and backward packets.
- Packet lengths.
- Flow timing statistics.
- TCP flags and indicators.
- Classification label (`Label`).

## 3.3 Initial Class Distribution

The initial exploration revealed the following distribution:

| Category | Number of records |
|---|---:|
| BENIGN | 2,273,097 |
| DoS Hulk | 231,073 |
| PortScan | 158,930 |
| DDoS | 128,027 |
| Other attacks | 39,616 |
| **Total** | **2,830,743** |

Normal traffic represents approximately 80.30% of the dataset, while malicious traffic represents approximately 19.70%.

This distribution reveals a class imbalance that must be considered when developing and evaluating Machine Learning models.

# 4. Data Preprocessing Using PySpark

Data preprocessing is an essential stage for improving data quality before performing analysis and Machine Learning.

## 4.1 Data Loading and Exploration

The eight CSV files were loaded using Spark DataFrames.

Initial exploration was performed to:

- Verify the number of records and columns.
- Examine column names and data types.
- Identify duplicated columns.
- Study the distribution of classification labels.
- Check for missing and invalid values.

A duplicated column named `Fwd Header Length_2` was identified. A comparison with the original column showed that both columns contained identical values. Therefore, the redundant column was removed.

## 4.2 Duplicate and Ambiguous Record Handling

The dataset analysis revealed duplicated records.

Out of 2,830,743 records, 308,381 additional copies were identified when comparing the original features without considering the source filename.

Further investigation also identified 698 groups of identical feature values associated with different labels. These groups represented 7,020 records.

This situation is important for Machine Learning because two records with identical features but different labels create ambiguity for classification.

For the Machine Learning experiment, these conflicting groups were excluded from the prepared dataset. This decision provides a more consistent dataset for the initial classification experiment.

## 4.3 Data Type Conversion

Initially, numerical values were loaded as strings.

The data types were converted into appropriate numerical types:

- `IntegerType` for ports, counters, and certain indicators.
- `LongType` for durations and large integer values.
- `DoubleType` for statistical measurements and decimal values.

This conversion allows Spark to perform numerical calculations, aggregations, and Machine Learning transformations correctly.

## 4.4 Handling Invalid Values

Two attributes contained non-finite values:

- `Flow Bytes/s`
- `Flow Packets/s`

The values `Infinity`, `-Infinity`, and `NaN` were replaced with NULL values.

A total of 2,867 records contained these invalid values in both affected attributes.

The records were preserved during this stage. Missing values were handled separately during Machine Learning preparation.

## 4.5 Data Storage Using Parquet

After preprocessing, the cleaned dataset was saved in Parquet format.

The processed dataset still contains 2,830,743 records.

Parquet provides several advantages:

- A format suitable for analytical workloads.
- Preservation of data types.
- Reduced storage requirements.
- Efficient reading with Apache Spark.

The storage size decreased from approximately 844 MB in CSV format to approximately 320 MB in Parquet format, representing a reduction of about 62%.

# 5. Data Analysis Using Spark SQL

After preprocessing, the Spark DataFrame was registered as a temporary view named `network_traffic`.

This view allows SQL queries to be executed directly on the data loaded into Spark.

Eight main analyses were performed.

## 5.1 Traffic Distribution by Label

**Objective:** Identify the most represented categories in the dataset.

A query using `GROUP BY` and `COUNT` was performed to calculate the number of records for each label.

Main results:

- BENIGN: 2,273,097.
- DoS Hulk: 231,073.
- PortScan: 158,930.
- DDoS: 128,027.

This analysis shows that normal traffic represents the majority of the dataset.

## 5.2 Normal vs Malicious Traffic Distribution

**Objective:** Compare the volume of normal traffic with malicious traffic.

The original labels were grouped into two categories:

- NORMAL: BENIGN traffic.
- ATTACK: All other categories.

Results:

| Traffic Type | Number of records | Percentage |
|---|---:|---:|
| NORMAL | 2,273,097 | 80.30% |
| ATTACK | 557,646 | 19.70% |

This analysis highlights the imbalance between the two classes.

## 5.3 Identification of the Most Frequent Attack Types

**Objective:** Identify the most frequent attack categories.

The results show that the three dominant attack categories are:

| Attack Type | Number of records | Share of attacks |
|---|---:|---:|
| DoS Hulk | 231,073 | 41.44% |
| PortScan | 158,930 | 28.50% |
| DDoS | 128,027 | 22.96% |

Together, these three categories represent approximately 92.90% of all malicious records.

## 5.4 Comparison of Normal and Malicious Flow Characteristics

**Objective:** Study statistical differences between normal and malicious network flows.

The following indicators were analyzed:

- Average flow duration.
- Average number of forward packets.
- Average number of backward packets.
- Average packet size.

Results:

| Indicator | NORMAL | ATTACK |
|---|---:|---:|
| Average duration | 11.22 s | 29.32 s |
| Average forward packets | 10.65 | 4.09 |
| Average backward packets | 12.14 | 3.28 |
| Average packet size | 124.09 | 468.72 |

These differences show that flow characteristics vary between the two traffic categories. However, averages alone cannot determine whether an individual flow is malicious.

## 5.5 Comparison of Flow Characteristics Across Attack Types

**Objective:** Analyze statistical differences between attack categories.

For example:

- DoS Hulk has an average duration of approximately 57.08 seconds.
- PortScan has an average duration of approximately 0.08 seconds.
- DDoS has an average packet size of approximately 822.61 bytes.

This analysis demonstrates that different attack categories have distinct statistical characteristics.

## 5.6 Percentile Analysis

**Objective:** Study the distribution of flow durations and packet sizes.

The 50th, 95th, and 99th percentiles were calculated to compare normal and malicious traffic distributions.

The 50th percentile represents the median, while the 95th and 99th percentiles help examine values in the upper part of the distribution.

This analysis complements average-based comparisons and provides additional information about variations in network flow characteristics.

## 5.7 Identification of Unusual Network Flows

**Objective:** Identify flows with statistically unusual characteristics.

A statistical method based on the 99th percentile thresholds of two attributes was applied:

- `Total Fwd Packets`
- `Flow Duration`

A flow was considered unusual when it exceeded at least one of these thresholds.

A total of 49,826 flows were identified as unusual.

This method identifies statistically atypical observations. However, it does not mean that every selected flow is malicious.

## 5.8 Analysis of Unusual Flow Characteristics

The identified flows were divided into three categories:

- Duration threshold exceeded only: 23,180.
- Packet count threshold exceeded only: 21,544.
- Both thresholds exceeded: 5,102.

This analysis helps distinguish different types of statistically unusual network behavior.

**Limitation:** The CSV files used in this project do not contain an explicit `Protocol` column. Therefore, protocol distribution analysis, which is required by the project specifications, remains a limitation of the current implementation.

# 6. Advanced Analysis: Machine Learning Using Spark MLlib

This section represents the advanced analysis of the project. Its objective is to develop classification models capable of distinguishing normal network traffic from malicious traffic.

## 6.1 Classification Problem Preparation

The problem was formulated as a binary classification task:

- BENIGN: Class 0, representing normal traffic.
- ATTACK: Class 1, representing malicious traffic.

The 77 numerical features of the dataset are used as input variables.

After excluding groups with conflicting labels, the prepared Machine Learning dataset contains 2,823,723 records.

## 6.2 Data Preparation for MLlib

Several transformations were performed using Spark MLlib:

1. Creation of a group identifier based on network flow features.
2. Separation of the dataset into training and testing sets while keeping identical feature groups in the same set to reduce data leakage.
3. Handling missing values using `Imputer`, with mean values learned exclusively from the training data.
4. Conversion of features into vectors using `VectorAssembler`.
5. Feature standardization for Logistic Regression using `StandardScaler`.

The resulting split contains approximately 80% training data and 20% testing data.

## 6.3 Classification Models

Two algorithms were trained:

- **Logistic Regression:** Used as a baseline classification model.
- **Random Forest:** Used to compare performance with an ensemble of decision trees.

Random Forest was trained without feature standardization because this algorithm does not require it.

The trained Random Forest is saved as a Spark MLlib model at
`models/random_forest_v1/`. The dashboard loads this model and the exact feature
metadata from `data/processed/ml_test_v1/` to perform live inference on uploaded CSV
records.

## 6.4 Model Evaluation

The models were evaluated using the following metrics:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- PR-AUC.
- Confusion matrix.

### Experimental Results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 89.25% | 99.14% |
| Precision | 88.06% | 99.76% |
| Recall | 52.55% | 95.85% |
| F1-score | 65.82% | 97.76% |
| ROC-AUC | 96.85% | 99.91% |
| PR-AUC | 89.18% | 99.72% |

Random Forest achieved better results across all the reported metrics.

Its recall of 95.85% indicates that it successfully identifies most of the malicious flows in the test dataset.

## 6.5 Feature Importance Analysis

The feature importance analysis of the Random Forest model identified the ten most influential variables.

Several of the highest-ranked features are related to packet size, including:

- Packet Length Std.
- Packet Length Variance.
- Max Packet Length.
- Average Packet Size.
- Bwd Packet Length Mean.

These results suggest that packet-size characteristics play an important role in the classification performed by the model.

Feature importance represents the model's relative use of features. It does not establish a causal relationship.

# 7. Interim Conclusion and Future Work

The first development phase of NetGuard-BD has successfully established a Big Data processing pipeline based on Apache Spark.

The main achievements include:

- Loading and processing more than 2.8 million records.
- Cleaning and preparing data using PySpark.
- Storing processed data in Parquet format.
- Performing eight analyses using Spark SQL.
- Identifying statistically unusual network flows.
- Developing and comparing two classification models using Spark MLlib.
- Creating an interactive dashboard using Streamlit.
- Adding live CSV upload and Random Forest inference to the dashboard.
- Providing saved-model test and 10-record sample workflows.

The preliminary results indicate that Random Forest performs better than Logistic Regression on the experimental test dataset.

**Remaining work:**

- Complete protocol distribution analysis using appropriate data sources.
- Expand dashboard input validation and support additional model export formats.
- Improve project documentation and reproducibility instructions.
- Further investigate model performance and limitations.
- Prepare the final demonstration and oral presentation.

This report describes the current state of the project and will be updated as development progresses.