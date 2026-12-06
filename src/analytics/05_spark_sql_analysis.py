
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# ==========================================
# 1. DISPLAY HELPERS
# ==========================================

def print_section(title):
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)


# ==========================================
# 2. CREATE SPARK SESSION
# ==========================================

spark = (
    SparkSession.builder
    .appName("NetGuard-BD-Spark-SQL")
    .master("local[2]")
    .config("spark.sql.debug.maxToStringFields", "100")
    .getOrCreate()
)

# Reduce unnecessary Spark logs
spark.sparkContext.setLogLevel("ERROR")


# ==========================================
# 3. LOAD PARQUET DATASET
# ==========================================

print_section("NETGUARD-BD | NETWORK TRAFFIC ANALYSIS")

df = spark.read.parquet(
    "data/processed/cic_ids2017_cleaned_v3"
)

df.createOrReplaceTempView("network_traffic")


# ==========================================
# 4. DATASET OVERVIEW
# ==========================================

print_section("DATASET OVERVIEW")

total_records = df.count()
total_columns = len(df.columns)

print(f"Total records : {total_records:,}")
print(f"Total columns : {total_columns}")
print(f"Dataset       : CIC-IDS2017")
print(f"Storage       : Parquet")


# ==========================================
# 5. SCHEMA SUMMARY
# ==========================================

print_section("SCHEMA SUMMARY")

schema_summary = (
    df.dtypes
)

for column_name, data_type in schema_summary:
    print(f"{column_name:<35} {data_type}")


# ==========================================
# 6. DATA PREVIEW
# ==========================================

print_section("DATA PREVIEW")

preview_columns = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Label"
]

df.select(*preview_columns).show(10, truncate=False)


# ==========================================
# 7. LABEL DISTRIBUTION
# ==========================================

print_section("TEMPORARY SQL VIEW")

print("SQL view created successfully: network_traffic")


print_section("TOTAL RECORD COUNT")

spark.sql("""
    SELECT COUNT(*) AS total_records
    FROM network_traffic
""").show(truncate=False)


# ==========================================
# 8. QUERY 1: TRAFFIC DISTRIBUTION BY LABEL
# ==========================================

print_section("QUERY 1 | TRAFFIC DISTRIBUTION BY LABEL")

query_1 = """
    SELECT
        TRIM(Label) AS traffic_label,
        COUNT(*) AS total_records,
        ROUND(
            COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (),
            2
        ) AS percentage
    FROM network_traffic
    GROUP BY TRIM(Label)
    ORDER BY total_records DESC
"""

result_1 = spark.sql(query_1)

result_1.show(20, truncate=False)


# ==========================================
# QUERY 2: NORMAL VS ATTACK TRAFFIC
# ==========================================

print_section("QUERY 2 | NORMAL VS ATTACK TRAFFIC")

query_2 = """
    SELECT
        CASE
            WHEN TRIM(Label) = 'BENIGN' THEN 'NORMAL'
            ELSE 'ATTACK'
        END AS traffic_type,

        COUNT(*) AS total_records,

        ROUND(
            COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (),
            2
        ) AS percentage

    FROM network_traffic

    GROUP BY
        CASE
            WHEN TRIM(Label) = 'BENIGN' THEN 'NORMAL'
            ELSE 'ATTACK'
        END

    ORDER BY total_records DESC
"""

result_2 = spark.sql(query_2)
result_2.show(truncate=False)

# ==========================================
# QUERY 3: MOST FREQUENT ATTACK TYPES
# ==========================================

print_section("QUERY 3 | MOST FREQUENT ATTACK TYPES")

query_3 = """
    SELECT
        TRIM(Label) AS attack_type,
        COUNT(*) AS total_records,

        ROUND(
            COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (),
            2
        ) AS percentage_of_attacks

    FROM network_traffic

    WHERE TRIM(Label) != 'BENIGN'

    GROUP BY TRIM(Label)

    ORDER BY total_records DESC
"""

result_3 = spark.sql(query_3)
result_3.show(20, truncate=False)

# ==========================================
# QUERY 3: MOST FREQUENT ATTACK TYPES
# ==========================================

print_section("QUERY 3 | MOST FREQUENT ATTACK TYPES")

query_3 = """
    SELECT
        TRIM(Label) AS attack_type,
        COUNT(*) AS total_records,

        ROUND(
            COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (),
            2
        ) AS percentage_of_attacks

    FROM network_traffic

    WHERE TRIM(Label) != 'BENIGN'

    GROUP BY TRIM(Label)

    ORDER BY total_records DESC
"""

result_3 = spark.sql(query_3)
result_3.show(20, truncate=False)

# ==========================================
# QUERY 4: NETWORK FLOW CHARACTERISTICS
# ==========================================

print_section("QUERY 4 | NETWORK FLOW CHARACTERISTICS")

query_4 = """
    SELECT
        CASE
            WHEN TRIM(Label) = 'BENIGN' THEN 'NORMAL'
            ELSE 'ATTACK'
        END AS traffic_type,

        COUNT(*) AS total_flows,

        ROUND(AVG(`Flow Duration`), 2)
            AS avg_flow_duration,

        ROUND(AVG(`Total Fwd Packets`), 2)
            AS avg_fwd_packets,

        ROUND(AVG(`Total Backward Packets`), 2)
            AS avg_bwd_packets,

        ROUND(AVG(`Average Packet Size`), 2)
            AS avg_packet_size

    FROM network_traffic

    GROUP BY
        CASE
            WHEN TRIM(Label) = 'BENIGN' THEN 'NORMAL'
            ELSE 'ATTACK'
        END

    ORDER BY total_flows DESC
"""

result_4 = spark.sql(query_4)
result_4.show(truncate=False)

# ==========================================
# QUERY 5: COMPARISON BETWEEN ATTACK TYPES
# ==========================================

print_section("QUERY 5 | COMPARISON BETWEEN ATTACK TYPES")

query_5 = """
    SELECT
        TRIM(Label) AS attack_type,

        COUNT(*) AS total_flows,

        ROUND(
            AVG(`Flow Duration`) / 1000000,
            2
        ) AS avg_duration_sec,

        ROUND(
            AVG(`Total Fwd Packets`),
            2
        ) AS avg_fwd_packets,

        ROUND(
            AVG(`Average Packet Size`),
            2
        ) AS avg_packet_size

    FROM network_traffic

    WHERE TRIM(Label) != 'BENIGN'

    GROUP BY TRIM(Label)

    ORDER BY total_flows DESC
"""

result_5 = spark.sql(query_5)
result_5.show(truncate=False)

# ==========================================
# QUERY 6: DETECTING UNUSUAL FLOW BEHAVIOUR
# ==========================================

print_section("QUERY 6 | DETECTING UNUSUAL FLOW BEHAVIOUR")

query_6 = """
    SELECT
        CASE
            WHEN TRIM(Label) = 'BENIGN' THEN 'NORMAL'
            ELSE 'ATTACK'
        END AS traffic_type,

        COUNT(*) AS total_flows,

        ROUND(
            percentile_approx(`Flow Duration`, 0.50) / 1000000,
            2
        ) AS median_duration_sec,

        ROUND(
            percentile_approx(`Flow Duration`, 0.95) / 1000000,
            2
        ) AS p95_duration_sec,

        ROUND(
            percentile_approx(`Flow Duration`, 0.99) / 1000000,
            2
        ) AS p99_duration_sec,

        ROUND(
            percentile_approx(`Average Packet Size`, 0.99),
            2
        ) AS p99_packet_size

    FROM network_traffic

    GROUP BY
        CASE
            WHEN TRIM(Label) = 'BENIGN' THEN 'NORMAL'
            ELSE 'ATTACK'
        END

    ORDER BY traffic_type
"""

result_6 = spark.sql(query_6)
result_6.show(truncate=False)

# ==========================================
# QUERY 7: IDENTIFYING UNUSUAL NETWORK FLOWS
# ==========================================

print_section("QUERY 7 | IDENTIFYING UNUSUAL NETWORK FLOWS")

query_7 = """
    WITH thresholds AS (
        SELECT
            percentile_approx(
                `Total Fwd Packets`, 0.99
            ) AS p99_fwd_packets,

            percentile_approx(
                `Flow Duration`, 0.99
            ) AS p99_duration

        FROM network_traffic
    ),

    unusual_flows AS (
        SELECT
            TRIM(Label) AS traffic_label,
            `Flow Duration` / 1000000.0 AS duration_sec,
            `Total Fwd Packets` AS fwd_packets,
            `Average Packet Size` AS avg_packet_size

        FROM network_traffic
        CROSS JOIN thresholds

        WHERE
            `Total Fwd Packets` > p99_fwd_packets
            OR `Flow Duration` > p99_duration
    )

    SELECT
        traffic_label,
        COUNT(*) AS unusual_flow_count,
        ROUND(AVG(duration_sec), 2) AS avg_duration_sec,
        ROUND(AVG(fwd_packets), 2) AS avg_fwd_packets

    FROM unusual_flows

    GROUP BY traffic_label

    ORDER BY unusual_flow_count DESC
"""

result_7 = spark.sql(query_7)
result_7.show(truncate=False)

# ==========================================
# QUERY 8: REASONS BEHIND UNUSUAL FLOWS
# ==========================================

print_section("QUERY 8 | REASONS BEHIND UNUSUAL FLOWS")

query_8 = """
    WITH thresholds AS (
        SELECT
            percentile_approx(
                `Total Fwd Packets`, 0.99
            ) AS p99_fwd_packets,

            percentile_approx(
                `Flow Duration`, 0.99
            ) AS p99_duration

        FROM network_traffic
    ),

    classified_flows AS (
        SELECT
            CASE
                WHEN
                    `Flow Duration` > p99_duration
                    AND `Total Fwd Packets` > p99_fwd_packets
                    THEN 'BOTH'

                WHEN
                    `Flow Duration` > p99_duration
                    THEN 'DURATION_ONLY'

                ELSE 'PACKETS_ONLY'
            END AS anomaly_reason

        FROM network_traffic
        CROSS JOIN thresholds

        WHERE
            `Flow Duration` > p99_duration
            OR `Total Fwd Packets` > p99_fwd_packets
    )

    SELECT
        anomaly_reason,
        COUNT(*) AS total_flows,

        ROUND(
            COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (),
            2
        ) AS percentage

    FROM classified_flows

    GROUP BY anomaly_reason

    ORDER BY total_flows DESC
"""

result_8 = spark.sql(query_8)
result_8.show(truncate=False)

# ==========================================
# 9. FINISH
# ==========================================

print_section("EXECUTION COMPLETED")

spark.stop()
