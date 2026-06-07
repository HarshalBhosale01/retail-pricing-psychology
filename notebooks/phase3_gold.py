from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, count, avg, sum as spark_sum, round as spark_round,
    when, lit, max as spark_max, min as spark_min,
    current_timestamp, expr
)
from pyspark.sql.types import DoubleType
import os

# ─── Spark Session ────────────────────────────────────────────────────────────
spark = SparkSession.builder \
    .appName("RetailPricing_Gold") \
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .config("spark.jars.packages", "io.delta:delta-spark_2.12:3.2.0") \
    .config("spark.driver.memory", "2g") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
print("✅ Spark Session started!")

SILVER_PATH = "data/silver/retail_transactions"
GOLD_PATH   = "data/gold"

# ─── Read Silver ──────────────────────────────────────────────────────────────
print("\n📥 Reading Silver Delta table...")
df = spark.read.format("delta").load(SILVER_PATH)
df.cache()
print(f"✅ Silver rows: {df.count():,}")

# ══════════════════════════════════════════════════════════════════════════════
# GOLD TABLE 1 — Charm Conversion Rate per Category
# "Does ₹999 actually convert better than ₹1000 per category?"
# ══════════════════════════════════════════════════════════════════════════════
print("\n📊 Gold Table 1: Charm Conversion Rate...")

charm_conv = df.groupBy("product_category", "price_type") \
    .agg(
        count("*").alias("total_transactions"),
        spark_sum("purchased").alias("total_purchases"),
        spark_round(avg("revenue"), 2).alias("avg_revenue")
    ) \
    .withColumn("conversion_rate",
        spark_round(col("total_purchases") / col("total_transactions"), 4)
    )

# Pivot to compare charm vs round side by side
charm_vs_round = df.filter(col("price_type").isin("charm", "round")) \
    .groupBy("product_category", "price_type") \
    .agg(
        count("*").alias("total_txn"),
        spark_sum("purchased").alias("purchases"),
    ) \
    .withColumn("conv_rate", spark_round(col("purchases") / col("total_txn"), 4))

gold1_path = f"{GOLD_PATH}/charm_conversion"
charm_conv.write.format("delta").mode("overwrite").save(gold1_path)
print("✅ Gold Table 1 saved!")
print("\n   Charm vs Round conversion by category:")
charm_vs_round.orderBy("product_category", "price_type").show(20)

# ══════════════════════════════════════════════════════════════════════════════
# GOLD TABLE 2 — Left Digit Effect Score per Category
# "How much more does ₹X99 sell vs ₹X+1000?"
# ══════════════════════════════════════════════════════════════════════════════
print("\n📊 Gold Table 2: Left Digit Effect Score...")

avg_by_type = df.filter(col("price_type").isin("charm", "round")) \
    .groupBy("product_category", "price_type") \
    .agg(
        spark_round(avg("quantity"), 4).alias("avg_qty"),
        spark_round(avg(col("purchased").cast(DoubleType())), 4).alias("avg_purchase_rate"),
        spark_round(avg("revenue"), 2).alias("avg_revenue")
    )

# Charm avg qty
charm_avg = avg_by_type.filter(col("price_type") == "charm") \
    .select(
        col("product_category"),
        col("avg_qty").alias("charm_avg_qty"),
        col("avg_purchase_rate").alias("charm_conv"),
        col("avg_revenue").alias("charm_avg_rev")
    )

# Round avg qty
round_avg = avg_by_type.filter(col("price_type") == "round") \
    .select(
        col("product_category"),
        col("avg_qty").alias("round_avg_qty"),
        col("avg_purchase_rate").alias("round_conv"),
        col("avg_revenue").alias("round_avg_rev")
    )

# Join and compute Left Digit Effect Score
left_digit = charm_avg.join(round_avg, on="product_category", how="inner") \
    .withColumn("left_digit_effect_score",
        spark_round(col("charm_conv") / col("round_conv"), 4)
    ) \
    .withColumn("verdict",
        when(col("left_digit_effect_score") > 1.05, "✅ Charm pricing WINS")
        .when(col("left_digit_effect_score") < 0.95, "❌ Round pricing WINS")
        .otherwise("➡️  No significant difference")
    )

gold2_path = f"{GOLD_PATH}/left_digit_effect"
left_digit.write.format("delta").mode("overwrite").save(gold2_path)
print("✅ Gold Table 2 saved!")
print("\n   Left Digit Effect Score by category:")
left_digit.select(
    "product_category",
    "charm_conv", "round_conv",
    "left_digit_effect_score", "verdict"
).orderBy("left_digit_effect_score", ascending=False).show(truncate=False)

# ══════════════════════════════════════════════════════════════════════════════
# GOLD TABLE 3 — Segment Susceptibility Index
# "Which customer segment is most influenced by charm pricing?"
# ══════════════════════════════════════════════════════════════════════════════
print("\n📊 Gold Table 3: Segment Susceptibility Index...")

seg_charm = df.filter(col("price_type") == "charm") \
    .groupBy("customer_segment", "age_group") \
    .agg(
        count("*").alias("total_txn"),
        spark_sum("purchased").alias("purchases"),
        spark_round(avg("revenue"), 2).alias("avg_revenue")
    ) \
    .withColumn("charm_conv_rate",
        spark_round(col("purchases") / col("total_txn"), 4)
    )

# Overall charm conversion (baseline)
overall_charm_conv = df.filter(col("price_type") == "charm") \
    .agg(
        spark_round(
            spark_sum("purchased").cast(DoubleType()) / count("*"), 4
        ).alias("overall_conv")
    ).first()["overall_conv"]

print(f"   Overall charm conversion baseline: {overall_charm_conv}")

# Susceptibility Index = segment_conv / overall_conv (normalized)
seg_susceptibility = seg_charm \
    .withColumn("susceptibility_index",
        spark_round(col("charm_conv_rate") / lit(overall_charm_conv), 4)
    ) \
    .withColumn("susceptibility_label",
        when(col("susceptibility_index") > 1.05, "High — Very susceptible")
        .when(col("susceptibility_index") < 0.95, "Low — Less susceptible")
        .otherwise("Medium — Average susceptibility")
    )

gold3_path = f"{GOLD_PATH}/segment_susceptibility"
seg_susceptibility.write.format("delta").mode("overwrite").save(gold3_path)
print("✅ Gold Table 3 saved!")
print("\n   Segment Susceptibility Index:")
seg_susceptibility.select(
    "customer_segment", "age_group",
    "charm_conv_rate", "susceptibility_index", "susceptibility_label"
).orderBy("susceptibility_index", ascending=False).show(15, truncate=False)

# ══════════════════════════════════════════════════════════════════════════════
# GOLD TABLE 4 — Revenue Delta
# "How much money are we making/losing due to charm pricing?"
# ══════════════════════════════════════════════════════════════════════════════
print("\n📊 Gold Table 4: Revenue Delta...")

rev_delta = df.filter(col("purchased") == 1) \
    .groupBy("product_category", "price_bracket", "price_type") \
    .agg(
        count("*").alias("total_purchases"),
        spark_round(spark_sum("revenue"), 2).alias("actual_revenue"),
        spark_round(spark_sum("round_price_revenue"), 2).alias("round_price_revenue"),
    ) \
    .withColumn("revenue_delta",
        spark_round(col("round_price_revenue") - col("actual_revenue"), 2)
    ) \
    .withColumn("revenue_delta_pct",
        spark_round(
            (col("round_price_revenue") - col("actual_revenue")) / col("actual_revenue") * 100,
        2)
    ) \
    .withColumn("recommendation",
        when(col("revenue_delta") > 0, "💡 Switch to round price — more revenue")
        .when(col("revenue_delta") < 0, "✅ Keep charm price — generating more revenue")
        .otherwise("➡️  No difference")
    )

gold4_path = f"{GOLD_PATH}/revenue_delta"
rev_delta.write.format("delta").mode("overwrite").save(gold4_path)
print("✅ Gold Table 4 saved!")
print("\n   Revenue Delta by category and price bracket:")
rev_delta.select(
    "product_category", "price_bracket", "price_type",
    "actual_revenue", "round_price_revenue",
    "revenue_delta", "recommendation"
).orderBy("revenue_delta", ascending=False).show(15, truncate=False)

# ══════════════════════════════════════════════════════════════════════════════
# GOLD TABLE 5 — Price Ending Performance
# "Which price ending (X99, X49, X95, X00) works best per category?"
# ══════════════════════════════════════════════════════════════════════════════
print("\n📊 Gold Table 5: Price Ending Performance...")

price_ending_perf = df.groupBy("product_category", "price_ending_label") \
    .agg(
        count("*").alias("total_txn"),
        spark_sum("purchased").alias("purchases"),
        spark_round(avg("revenue"), 2).alias("avg_revenue"),
        spark_round(avg("rating"), 2).alias("avg_rating")
    ) \
    .withColumn("conv_rate",
        spark_round(col("purchases") / col("total_txn"), 4)
    ) \
    .filter(col("price_ending_label") != "Other")

gold5_path = f"{GOLD_PATH}/price_ending_performance"
price_ending_perf.write.format("delta").mode("overwrite").save(gold5_path)
print("✅ Gold Table 5 saved!")
print("\n   Price ending performance:")
price_ending_perf.orderBy(
    "product_category", "conv_rate", ascending=[True, False]
).show(20, truncate=False)

# ══════════════════════════════════════════════════════════════════════════════
# GOLD TABLE 6 — City Tier Analysis
# "Do Tier1/Tier2/Tier3 customers respond differently to charm pricing?"
# ══════════════════════════════════════════════════════════════════════════════
print("\n📊 Gold Table 6: City Tier Analysis...")

city_analysis = df.filter(col("price_type").isin("charm", "round")) \
    .groupBy("city_tier", "price_type", "price_bracket") \
    .agg(
        count("*").alias("total_txn"),
        spark_sum("purchased").alias("purchases"),
        spark_round(avg("revenue"), 2).alias("avg_revenue"),
        spark_round(avg("rating"), 2).alias("avg_rating")
    ) \
    .withColumn("conv_rate",
        spark_round(col("purchases") / col("total_txn"), 4)
    )

gold6_path = f"{GOLD_PATH}/city_tier_analysis"
city_analysis.write.format("delta").mode("overwrite").save(gold6_path)
print("✅ Gold Table 6 saved!")
print("\n   City tier charm vs round conversion:")
city_analysis.orderBy("city_tier", "price_type", "price_bracket").show(20)

# ─── Final Summary ────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("🎉 PHASE 3 COMPLETE — ALL GOLD TABLES READY!")
print("="*60)
print("""
Gold Tables Created:
  ✅ Table 1 — charm_conversion       (Charm vs Round per category)
  ✅ Table 2 — left_digit_effect      (Left Digit Effect Score)
  ✅ Table 3 — segment_susceptibility (Customer segment analysis)
  ✅ Table 4 — revenue_delta          (Revenue impact in ₹)
  ✅ Table 5 — price_ending_perf      (X99 vs X49 vs X95 vs X00)
  ✅ Table 6 — city_tier_analysis     (Tier1 vs Tier2 vs Tier3)
""")

spark.stop()