from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, when, lit, lower, trim, hour, month, year,
    dayofweek, count, avg, round as spark_round,
    current_timestamp, regexp_extract
)
from pyspark.sql.types import IntegerType, DoubleType
import os

# ─── Spark Session ────────────────────────────────────────────────────────────
spark = SparkSession.builder \
    .appName("RetailPricing_Silver") \
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .config("spark.jars.packages", "io.delta:delta-spark_2.12:3.2.0") \
    .config("spark.driver.memory", "2g") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
print("✅ Spark Session started!")

# ─── Paths ────────────────────────────────────────────────────────────────────
BRONZE_PATH = "data/bronze/retail_transactions"
SILVER_PATH = "data/silver/retail_transactions"

# ─── Step 1: Read Bronze ──────────────────────────────────────────────────────
print("\n📥 Reading Bronze Delta table...")
df = spark.read.format("delta").load(BRONZE_PATH)
print(f"✅ Bronze rows loaded: {df.count():,}")

# ─── Step 2: Handle Nulls ─────────────────────────────────────────────────────
print("\n🧹 Step 2: Handling nulls...")
null_before = df.filter(
    col("age").isNull() | col("gender").isNull()
).count()
print(f"   Null rows before: {null_before:,}")

df = df \
    .fillna({"gender": "Unknown"}) \
    .fillna({"age": df.agg(avg("age")).first()[0]}) \
    .filter(col("transaction_id").isNotNull()) \
    .filter(col("price").isNotNull()) \
    .filter(col("product_category").isNotNull()) \
    .dropDuplicates(["transaction_id"])

print(f"   Rows after cleaning: {df.count():,}")

# ─── Step 3: Fix Data Types ───────────────────────────────────────────────────
print("\n🔧 Step 3: Fixing data types...")
df = df \
    .withColumn("age", col("age").cast(IntegerType())) \
    .withColumn("price", col("price").cast(IntegerType())) \
    .withColumn("quantity", col("quantity").cast(IntegerType())) \
    .withColumn("purchased", col("purchased").cast(IntegerType())) \
    .withColumn("rating", col("rating").cast(DoubleType())) \
    .withColumn("product_category", trim(lower(col("product_category")))) \
    .withColumn("gender", trim(col("gender")))

print("   ✅ Data types fixed!")

# ─── Step 4: Price Classification ────────────────────────────────────────────
print("\n💰 Step 4: Classifying prices...")

# Extract last 2 digits of price
df = df.withColumn("price_ending",
    (col("price") % 100).cast(IntegerType())
)

# Classify price type
df = df.withColumn("price_type",
    when(col("price_ending").isin(99, 49, 95, 98, 97), "charm")
    .when(col("price_ending").isin(0, 50), "round")
    .otherwise("other")
)

# Price bracket
df = df.withColumn("price_bracket",
    when(col("price") < 500, "Budget")
    .when((col("price") >= 500) & (col("price") < 2000), "Mid-Range")
    .when((col("price") >= 2000) & (col("price") < 10000), "Premium")
    .otherwise("Luxury")
)

# Price ending label
df = df.withColumn("price_ending_label",
    when(col("price_ending") == 99, "X99")
    .when(col("price_ending") == 49, "X49")
    .when(col("price_ending") == 95, "X95")
    .when(col("price_ending") == 0,  "X00")
    .when(col("price_ending") == 50, "X50")
    .otherwise("Other")
)

price_dist = df.groupBy("price_type").count().orderBy("count", ascending=False)
print("   Price type distribution:")
price_dist.show()

# ─── Step 5: Customer Segmentation ───────────────────────────────────────────
print("\n👥 Step 5: Customer segmentation...")

# Age group
df = df.withColumn("age_group",
    when(col("age") < 25, "Gen-Z (18-24)")
    .when((col("age") >= 25) & (col("age") < 35), "Millennial (25-34)")
    .when((col("age") >= 35) & (col("age") < 50), "Gen-X (35-49)")
    .otherwise("Boomer (50+)")
)

# Purchase frequency per customer
purchase_freq = df.filter(col("purchased") == 1) \
    .groupBy("customer_id") \
    .agg(count("*").alias("purchase_count"))

df = df.join(purchase_freq, on="customer_id", how="left")
df = df.fillna({"purchase_count": 0})

# Customer loyalty segment
df = df.withColumn("customer_segment",
    when(col("purchase_count") == 1, "New")
    .when((col("purchase_count") >= 2) & (col("purchase_count") <= 5), "Regular")
    .when(col("purchase_count") > 5, "Loyal")
    .otherwise("Visitor")
)

seg_dist = df.groupBy("customer_segment").count().orderBy("count", ascending=False)
print("   Customer segment distribution:")
seg_dist.show()

# ─── Step 6: Time Features ────────────────────────────────────────────────────
print("\n🕐 Step 6: Adding time features...")
df = df \
    .withColumn("order_hour", hour(col("order_datetime"))) \
    .withColumn("order_month", month(col("order_datetime"))) \
    .withColumn("order_year", year(col("order_datetime"))) \
    .withColumn("order_dayofweek", dayofweek(col("order_datetime")))

# Time of day bucket
df = df.withColumn("time_of_day",
    when((col("order_hour") >= 6) & (col("order_hour") < 12), "Morning")
    .when((col("order_hour") >= 12) & (col("order_hour") < 17), "Afternoon")
    .when((col("order_hour") >= 17) & (col("order_hour") < 21), "Evening")
    .otherwise("Night")
)

print("   ✅ Time features added!")

# ─── Step 7: Revenue Column ───────────────────────────────────────────────────
print("\n💵 Step 7: Computing revenue...")
df = df.withColumn("revenue",
    when(col("purchased") == 1,
         col("price") * col("quantity")
    ).otherwise(lit(0))
)

# Simulated round price (for delta calculation in Gold)
df = df.withColumn("round_price",
    when(col("price_type") == "charm",
         ((col("price") / 100).cast(IntegerType()) + 1) * 100
    ).otherwise(col("price"))
)

df = df.withColumn("round_price_revenue",
    when(col("purchased") == 1,
         col("round_price") * col("quantity")
    ).otherwise(lit(0))
)

print("   ✅ Revenue computed!")

# ─── Step 8: Add processed timestamp ─────────────────────────────────────────
df = df.withColumn("processed_at", current_timestamp())

# ─── Step 9: Write Silver Delta Table ────────────────────────────────────────
print(f"\n💾 Writing Silver Delta table to: {SILVER_PATH}")
df.write \
    .format("delta") \
    .mode("overwrite") \
    .save(SILVER_PATH)

print("✅ Silver Delta table written!")

# ─── Step 10: Verify + Summary ───────────────────────────────────────────────
print("\n🔍 Verifying Silver table...")
df_verify = spark.read.format("delta").load(SILVER_PATH)
total = df_verify.count()
print(f"✅ Silver table row count: {total:,}")

print("\n📊 Silver table schema:")
df_verify.printSchema()

print("\n📊 Sample Silver rows:")
df_verify.select(
    "transaction_id", "price", "price_type",
    "price_ending_label", "price_bracket",
    "age_group", "customer_segment",
    "city_tier", "time_of_day", "revenue"
).show(5, truncate=False)

print("\n📊 Price bracket distribution:")
df_verify.groupBy("price_bracket") \
    .count() \
    .orderBy("count", ascending=False) \
    .show()

print("\n📊 Age group distribution:")
df_verify.groupBy("age_group") \
    .count() \
    .orderBy("count", ascending=False) \
    .show()

print("\n Phase 2 Complete — Silver layer ready!")
spark.stop()