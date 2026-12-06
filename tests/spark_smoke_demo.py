
from pyspark.sql import SparkSession
from pyspark.sql.functions import count, avg, sum

# 1. Create a Spark session
spark = (
    SparkSession.builder
    .master("local[2]")
    .appName("NetGuard-BD")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# 2. Create a small example network traffic dataset
data = [
    ("TCP", 120, 15, 1200, "BENIGN"),
    ("UDP", 80, 8, 600, "BENIGN"),
    ("TCP", 500, 80, 9000, "ATTACK"),
    ("UDP", 300, 45, 7000, "ATTACK"),
    ("TCP", 100, 12, 1000, "BENIGN"),
    ("ICMP", 50, 5, 300, "BENIGN"),
]

columns = [
    "protocol",
    "duration_ms",
    "packets",
    "bytes",
    "label"
]

df = spark.createDataFrame(data, columns)

# 3. Explore the dataset
print("Dataset schema:")
df.printSchema()

print("Dataset records:")
df.show()

# 4. Analyze traffic by label
print("Traffic distribution:")
df.groupBy("label").agg(
    count("*").alias("total_flows"),
    avg("duration_ms").alias("avg_duration")
).show()

# 5. Analyze traffic by protocol
print("Traffic by protocol:")
df.groupBy("protocol").agg(
    count("*").alias("total_flows"),
    sum("bytes").alias("total_bytes")
).show()

# 6. Stop Spark
spark.stop()
