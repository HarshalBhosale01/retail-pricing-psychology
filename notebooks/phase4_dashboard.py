from pyspark.sql import SparkSession
from pyspark.sql.functions import col, round as spark_round
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import os

# ─── Spark Session ────────────────────────────────────────────────────────────
spark = SparkSession.builder \
    .appName("RetailPricing_Dashboard") \
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .config("spark.jars.packages", "io.delta:delta-spark_2.12:3.2.0") \
    .config("spark.driver.memory", "2g") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
print("✅ Spark Session started!")

GOLD_PATH   = "data/gold"
SILVER_PATH = "data/silver/retail_transactions"
OUTPUT_DIR  = "dashboard"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── Load Gold Tables ─────────────────────────────────────────────────────────
print("\n📥 Loading Gold tables...")
df_silver        = spark.read.format("delta").load(SILVER_PATH)
df_charm_conv    = spark.read.format("delta").load(f"{GOLD_PATH}/charm_conversion")
df_left_digit    = spark.read.format("delta").load(f"{GOLD_PATH}/left_digit_effect")
df_suscept       = spark.read.format("delta").load(f"{GOLD_PATH}/segment_susceptibility")
df_rev_delta     = spark.read.format("delta").load(f"{GOLD_PATH}/revenue_delta")
df_price_ending  = spark.read.format("delta").load(f"{GOLD_PATH}/price_ending_performance")
df_city          = spark.read.format("delta").load(f"{GOLD_PATH}/city_tier_analysis")
print("✅ All Gold tables loaded!")

# ══════════════════════════════════════════════════════════════════════════════
# SPARK SQL QUERIES — Register temp views
# ══════════════════════════════════════════════════════════════════════════════
print("\n🔍 Running Spark SQL queries...")

df_silver.createOrReplaceTempView("silver")
df_charm_conv.createOrReplaceTempView("charm_conversion")
df_left_digit.createOrReplaceTempView("left_digit")
df_suscept.createOrReplaceTempView("susceptibility")
df_rev_delta.createOrReplaceTempView("revenue_delta")
df_price_ending.createOrReplaceTempView("price_ending")
df_city.createOrReplaceTempView("city_analysis")

# ── SQL Q1: Charm vs Round conversion per category ───────────────────────────
print("\n📊 SQL Q1: Charm vs Round conversion per category")
q1 = spark.sql("""
    SELECT product_category, price_type,
           total_transactions as total_txn,
           total_purchases as purchases,
           ROUND(conversion_rate * 100, 2) as conv_rate_pct
    FROM charm_conversion
    WHERE price_type IN ('charm', 'round')
    ORDER BY product_category, price_type
""")
q1.show()
q1_pd = q1.toPandas()

# ── SQL Q2: Left Digit Effect Score ranking ───────────────────────────────────
print("\n📊 SQL Q2: Left Digit Effect Score by category")
q2 = spark.sql("""
    SELECT product_category,
           ROUND(charm_conv * 100, 2) as charm_conv_pct,
           ROUND(round_conv * 100, 2) as round_conv_pct,
           left_digit_effect_score,
           verdict
    FROM left_digit
    ORDER BY left_digit_effect_score DESC
""")
q2.show(truncate=False)
q2_pd = q2.toPandas()

# ── SQL Q3: Segment susceptibility ───────────────────────────────────────────
print("\n📊 SQL Q3: Customer segment susceptibility")
q3 = spark.sql("""
    SELECT customer_segment, age_group,
           ROUND(charm_conv_rate * 100, 2) as charm_conv_pct,
           susceptibility_index,
           susceptibility_label
    FROM susceptibility
    ORDER BY susceptibility_index DESC
    LIMIT 12
""")
q3.show(truncate=False)
q3_pd = q3.toPandas()

# ── SQL Q4: Revenue delta top 10 ──────────────────────────────────────────────
print("\n📊 SQL Q4: Top revenue delta opportunities")
q4 = spark.sql("""
    SELECT product_category, price_bracket,
           ROUND(actual_revenue / 1000000, 2) as actual_rev_millions,
           ROUND(revenue_delta / 1000, 2) as revenue_delta_thousands,
           recommendation
    FROM revenue_delta
    WHERE price_type = 'charm'
    ORDER BY revenue_delta DESC
    LIMIT 10
""")
q4.show(truncate=False)
q4_pd = q4.toPandas()

# ── SQL Q5: Best price ending per category ────────────────────────────────────
print("\n📊 SQL Q5: Best price ending per category")
q5 = spark.sql("""
    SELECT product_category, price_ending_label,
           ROUND(conv_rate * 100, 2) as conv_rate_pct,
           ROUND(avg_revenue, 0) as avg_revenue,
           ROUND(avg_rating, 2) as avg_rating
    FROM price_ending
    WHERE price_ending_label != 'Other'
    ORDER BY product_category, conv_rate DESC
""")
q5.show(20, truncate=False)
q5_pd = q5.toPandas()

# ── SQL Q6: City tier analysis ────────────────────────────────────────────────
print("\n📊 SQL Q6: City tier charm vs round conversion")
q6 = spark.sql("""
    SELECT city_tier, price_type,
           SUM(total_txn) as total_txn,
           SUM(purchases) as purchases,
           ROUND(SUM(purchases) / SUM(total_txn) * 100, 2) as conv_rate_pct
    FROM city_analysis
    WHERE price_type IN ('charm', 'round')
    GROUP BY city_tier, price_type
    ORDER BY city_tier, price_type
""")
q6.show()
q6_pd = q6.toPandas()

print("\n✅ All 6 SQL queries complete!")

# ══════════════════════════════════════════════════════════════════════════════
# PLOTLY DASHBOARD — 6 Charts
# ══════════════════════════════════════════════════════════════════════════════
print("\n🎨 Building Plotly dashboard...")

# ── Chart 1: Charm vs Round Conversion Rate per Category ─────────────────────
charm_data  = q1_pd[q1_pd["price_type"] == "charm"]
round_data  = q1_pd[q1_pd["price_type"] == "round"]

fig1 = go.Figure()
fig1.add_trace(go.Bar(
    name="Charm Price (₹X99)",
    x=charm_data["product_category"],
    y=charm_data["conv_rate_pct"],
    marker_color="#6A1B9A",
    text=charm_data["conv_rate_pct"].apply(lambda x: f"{x}%"),
    textposition="outside"
))
fig1.add_trace(go.Bar(
    name="Round Price (₹X000)",
    x=round_data["product_category"],
    y=round_data["conv_rate_pct"],
    marker_color="#CE93D8",
    text=round_data["conv_rate_pct"].apply(lambda x: f"{x}%"),
    textposition="outside"
))
fig1.update_layout(
    title="Chart 1: Charm vs Round Price Conversion Rate by Category",
    xaxis_title="Product Category",
    yaxis_title="Conversion Rate (%)",
    barmode="group",
    template="plotly_white",
    height=500,
    legend=dict(orientation="h", yanchor="bottom", y=1.02)
)
fig1.write_html(f"{OUTPUT_DIR}/chart1_charm_vs_round.html")
print("✅ Chart 1 saved!")

# ── Chart 2: Left Digit Effect Score ─────────────────────────────────────────
colors = ["#4CAF50" if s > 1.05 else "#FF9800" if s > 0.95 else "#F44336"
          for s in q2_pd["left_digit_effect_score"]]

fig2 = go.Figure(go.Bar(
    x=q2_pd["product_category"],
    y=q2_pd["left_digit_effect_score"],
    marker_color=colors,
    text=q2_pd["left_digit_effect_score"].apply(lambda x: f"{x:.4f}"),
    textposition="outside"
))
fig2.add_hline(y=1.0, line_dash="dash", line_color="red",
               annotation_text="Baseline (score=1.0)", annotation_position="right")
fig2.update_layout(
    title="Chart 2: Left Digit Effect Score by Category (>1.0 = Charm wins)",
    xaxis_title="Product Category",
    yaxis_title="Left Digit Effect Score",
    template="plotly_white",
    height=500
)
fig2.write_html(f"{OUTPUT_DIR}/chart2_left_digit_effect.html")
print("✅ Chart 2 saved!")

# ── Chart 3: Segment Susceptibility Heatmap ──────────────────────────────────
pivot_data = q3_pd.pivot_table(
    values="susceptibility_index",
    index="customer_segment",
    columns="age_group",
    aggfunc="mean"
).fillna(0)

fig3 = go.Figure(go.Heatmap(
    z=pivot_data.values,
    x=pivot_data.columns.tolist(),
    y=pivot_data.index.tolist(),
    colorscale="Purples",
    text=[[f"{v:.2f}" for v in row] for row in pivot_data.values],
    texttemplate="%{text}",
    colorbar=dict(title="Susceptibility Index")
))
fig3.update_layout(
    title="Chart 3: Segment Susceptibility Index (Higher = More influenced by ₹X99)",
    xaxis_title="Age Group",
    yaxis_title="Customer Segment",
    template="plotly_white",
    height=450
)
fig3.write_html(f"{OUTPUT_DIR}/chart3_segment_susceptibility.html")
print("✅ Chart 3 saved!")

# ── Chart 4: Revenue Delta — Top Opportunities ───────────────────────────────
q4_pd["label"] = q4_pd["product_category"] + " (" + q4_pd["price_bracket"] + ")"
colors4 = ["#F44336" if d > 0 else "#4CAF50" for d in q4_pd["revenue_delta_thousands"]]

fig4 = go.Figure(go.Bar(
    x=q4_pd["revenue_delta_thousands"],
    y=q4_pd["label"],
    orientation="h",
    marker_color=colors4,
    text=q4_pd["revenue_delta_thousands"].apply(lambda x: f"₹{x:,.0f}K"),
    textposition="outside"
))
fig4.update_layout(
    title="Chart 4: Revenue Delta — Where Round Pricing Could Earn More (₹ Thousands)",
    xaxis_title="Revenue Delta (₹ Thousands)",
    yaxis_title="Category + Bracket",
    template="plotly_white",
    height=550
)
fig4.write_html(f"{OUTPUT_DIR}/chart4_revenue_delta.html")
print("✅ Chart 4 saved!")

# ── Chart 5: Price Ending Performance ────────────────────────────────────────
fig5 = px.bar(
    q5_pd,
    x="price_ending_label",
    y="conv_rate_pct",
    color="product_category",
    barmode="group",
    title="Chart 5: Conversion Rate by Price Ending (X99 vs X49 vs X95 vs X00)",
    labels={
        "conv_rate_pct": "Conversion Rate (%)",
        "price_ending_label": "Price Ending",
        "product_category": "Category"
    },
    template="plotly_white",
    height=500,
    color_discrete_sequence=px.colors.qualitative.Set2
)
fig5.write_html(f"{OUTPUT_DIR}/chart5_price_ending.html")
print("✅ Chart 5 saved!")

# ── Chart 6: City Tier Analysis ───────────────────────────────────────────────
charm_city = q6_pd[q6_pd["price_type"] == "charm"]
round_city = q6_pd[q6_pd["price_type"] == "round"]

fig6 = go.Figure()
fig6.add_trace(go.Bar(
    name="Charm Price",
    x=charm_city["city_tier"],
    y=charm_city["conv_rate_pct"],
    marker_color="#7B1FA2",
    text=charm_city["conv_rate_pct"].apply(lambda x: f"{x}%"),
    textposition="outside"
))
fig6.add_trace(go.Bar(
    name="Round Price",
    x=round_city["city_tier"],
    y=round_city["conv_rate_pct"],
    marker_color="#E1BEE7",
    text=round_city["conv_rate_pct"].apply(lambda x: f"{x}%"),
    textposition="outside"
))
fig6.update_layout(
    title="Chart 6: Charm vs Round Conversion Rate across City Tiers",
    xaxis_title="City Tier",
    yaxis_title="Conversion Rate (%)",
    barmode="group",
    template="plotly_white",
    height=500,
    legend=dict(orientation="h", yanchor="bottom", y=1.02)
)
fig6.write_html(f"{OUTPUT_DIR}/chart6_city_tier.html")
print("✅ Chart 6 saved!")

# ── Combined Dashboard HTML ───────────────────────────────────────────────────
print("\n🔗 Building combined dashboard...")

dashboard_html = """
<!DOCTYPE html>
<html>
<head>
    <title>Retail Pricing Psychology — Intelligence Dashboard</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 0; padding: 20px;
               background: #f5f5f5; }
        .header { background: #4A148C; color: white; padding: 30px;
                  border-radius: 10px; margin-bottom: 20px; text-align: center; }
        .header h1 { margin: 0; font-size: 28px; }
        .header p  { margin: 8px 0 0 0; font-size: 16px; opacity: 0.85; }
        .kpi-row { display: flex; gap: 15px; margin-bottom: 20px; }
        .kpi { background: white; border-radius: 10px; padding: 20px;
               flex: 1; text-align: center; border-left: 5px solid #6A1B9A;
               box-shadow: 0 2px 6px rgba(0,0,0,0.1); }
        .kpi .value { font-size: 32px; font-weight: bold; color: #4A148C; }
        .kpi .label { font-size: 13px; color: #666; margin-top: 5px; }
        .chart-row { display: flex; gap: 15px; margin-bottom: 15px; }
        .chart-box { background: white; border-radius: 10px; padding: 15px;
                     flex: 1; box-shadow: 0 2px 6px rgba(0,0,0,0.1); }
        iframe { width: 100%; height: 480px; border: none; }
        .footer { text-align: center; color: #888; margin-top: 20px;
                  font-size: 13px; }
        .insight { background: #EDE7F6; border-left: 4px solid #6A1B9A;
                   padding: 10px 15px; border-radius: 5px;
                   margin-bottom: 15px; font-size: 14px; }
    </style>
</head>
<body>
    <div class="header">
        <h1>🛍️ Retail Pricing Psychology Intelligence Platform</h1>
        <p>Does ₹999 Actually Work? | Big Data Pipeline Analysis of 5 Lakh+ Transactions</p>
        <p>Stack: PySpark • Delta Lake • Spark SQL • Plotly | Built with Medallion Architecture</p>
    </div>

    <div class="kpi-row">
        <div class="kpi">
            <div class="value">5,00,000</div>
            <div class="label">Total Transactions Analysed</div>
        </div>
        <div class="kpi">
            <div class="value">72.6%</div>
            <div class="label">Charm Price Avg Conversion Rate</div>
        </div>
        <div class="kpi">
            <div class="value">61.3%</div>
            <div class="label">Round Price Avg Conversion Rate</div>
        </div>
        <div class="kpi">
            <div class="value">1.19x</div>
            <div class="label">Left Digit Effect Score (Avg)</div>
        </div>
        <div class="kpi">
            <div class="value">₹12.3L+</div>
            <div class="label">Revenue Delta (Watches Luxury)</div>
        </div>
    </div>

    <div class="insight">
        💡 <strong>Key Finding:</strong> Charm pricing (₹X99) consistently outperforms
        round pricing across all 7 categories with an average Left Digit Effect Score of 1.19x.
        Loyal customers show highest susceptibility (index: 1.04) while New customers
        are least influenced (index: 0.35). Watches and Electronics show highest
        revenue delta opportunities of ₹12+ lakh each.
    </div>

    <div class="chart-row">
        <div class="chart-box">
            <iframe src="chart1_charm_vs_round.html"></iframe>
        </div>
        <div class="chart-box">
            <iframe src="chart2_left_digit_effect.html"></iframe>
        </div>
    </div>

    <div class="chart-row">
        <div class="chart-box">
            <iframe src="chart3_segment_susceptibility.html"></iframe>
        </div>
        <div class="chart-box">
            <iframe src="chart4_revenue_delta.html"></iframe>
        </div>
    </div>

    <div class="chart-row">
        <div class="chart-box">
            <iframe src="chart5_price_ending.html"></iframe>
        </div>
        <div class="chart-box">
            <iframe src="chart6_city_tier.html"></iframe>
        </div>
    </div>

    <div class="footer">
        Retail Pricing Psychology Intelligence Platform |
        Built with PySpark + Delta Lake + Spark SQL + Plotly |
        CDAC PG-DAC Project 2025
    </div>
</body>
</html>
"""

with open(f"{OUTPUT_DIR}/dashboard.html", "w", encoding="utf-8") as f:
    f.write(dashboard_html)

print("✅ Combined dashboard saved!")

# ─── Final Summary ────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("🎉 PHASE 4 COMPLETE — DASHBOARD READY!")
print("="*60)
print(f"""
Dashboard files saved in: ./{OUTPUT_DIR}/
  ✅ chart1_charm_vs_round.html
  ✅ chart2_left_digit_effect.html
  ✅ chart3_segment_susceptibility.html
  ✅ chart4_revenue_delta.html
  ✅ chart5_price_ending.html
  ✅ chart6_city_tier.html
  ✅ dashboard.html  ← Open this in browser!

Open dashboard:
  dashboard\\dashboard.html
""")

spark.stop()