import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import os

np.random.seed(42)
random.seed(42)

NUM_RECORDS = 500000

print("Generating 5 lakh retail transactions...")

# Indian cities with tiers
cities = {
    "Tier1": ["Mumbai", "Delhi", "Bangalore", "Chennai", "Hyderabad", "Kolkata"],
    "Tier2": ["Pune", "Ahmedabad", "Surat", "Jaipur", "Lucknow", "Kanpur"],
    "Tier3": ["Nagpur", "Indore", "Bhopal", "Patna", "Vadodara", "Agra"]
}

all_cities = []
city_tier_map = {}
for tier, city_list in cities.items():
    for city in city_list:
        all_cities.append(city)
        city_tier_map[city] = tier

# Product categories with typical price ranges
categories = {
    "Clothing":     {"min": 299,  "max": 4999},
    "Footwear":     {"min": 499,  "max": 7999},
    "Electronics":  {"min": 999,  "max": 49999},
    "Accessories":  {"min": 199,  "max": 2999},
    "Home_Decor":   {"min": 399,  "max": 9999},
    "Sportswear":   {"min": 599,  "max": 5999},
    "Watches":      {"min": 1999, "max": 49999},
}

# Charm price endings (psychological pricing)
charm_endings = [99, 49, 95, 49]
round_endings = [0, 500]

def generate_charm_price(min_price, max_price):
    """Generate a charm price (ending in 99, 49, 95)"""
    base = random.randint(min_price // 100, max_price // 100)
    ending = random.choice(charm_endings)
    price = base * 100 + ending
    return max(min_price, min(max_price, price))

def generate_round_price(min_price, max_price):
    """Generate a round price (ending in 000, 500)"""
    base = random.randint(min_price // 500, max_price // 500)
    ending = random.choice(round_endings)
    price = base * 500 + ending
    return max(min_price, min(max_price, price))

def generate_other_price(min_price, max_price):
    """Generate a random price"""
    return random.randint(min_price, max_price)

# Generate records
records = []
start_date = datetime(2023, 1, 1)
end_date = datetime(2024, 12, 31)
date_range = (end_date - start_date).days

customer_ids = [f"CUST{str(i).zfill(6)}" for i in range(1, 50001)]

print("Building records...")

for i in range(NUM_RECORDS):
    if i % 50000 == 0:
        print(f"  {i:,} records done...")

    category = random.choice(list(categories.keys()))
    cat_range = categories[category]
    city = random.choice(all_cities)
    tier = city_tier_map[city]
    customer_id = random.choice(customer_ids)
    age = random.randint(18, 65)

    # Price type distribution: 65% charm, 20% round, 15% other
    price_roll = random.random()
    if price_roll < 0.65:
        price = generate_charm_price(cat_range["min"], cat_range["max"])
        price_type = "charm"
    elif price_roll < 0.85:
        price = generate_round_price(cat_range["min"], cat_range["max"])
        price_type = "round"
    else:
        price = generate_other_price(cat_range["min"], cat_range["max"])
        price_type = "other"

    quantity = random.choices([1, 2, 3, 4, 5], weights=[60, 25, 10, 3, 2])[0]

    # Purchase probability — charm prices convert slightly better
    if price_type == "charm":
        purchased = random.choices([1, 0], weights=[73, 27])[0]
    elif price_type == "round":
        purchased = random.choices([1, 0], weights=[61, 39])[0]
    else:
        purchased = random.choices([1, 0], weights=[65, 35])[0]

    # Rating — purchased items get rating
    if purchased:
        rating = random.choices([1, 2, 3, 4, 5], weights=[3, 7, 15, 40, 35])[0]
    else:
        rating = None

    order_date = start_date + timedelta(days=random.randint(0, date_range))
    hour = random.choices(
        range(24),
        weights=[1,1,1,1,1,1,2,4,6,7,8,9,10,9,8,7,8,9,10,9,7,6,4,2]
    )[0]
    order_datetime = order_date.replace(hour=hour)

    gender = random.choice(["Male", "Female"])

    records.append({
        "transaction_id": f"TXN{str(i+1).zfill(7)}",
        "customer_id": customer_id,
        "order_datetime": order_datetime.strftime("%Y-%m-%d %H:%M:%S"),
        "age": age,
        "gender": gender,
        "city": city,
        "city_tier": tier,
        "product_category": category,
        "price": price,
        "price_type_actual": price_type,
        "quantity": quantity,
        "purchased": purchased,
        "rating": rating,
    })

print("Creating DataFrame...")
df = pd.DataFrame(records)

# Add some nulls to make it realistic (Silver layer will clean these)
null_indices = np.random.choice(df.index, size=int(NUM_RECORDS * 0.02), replace=False)
df.loc[null_indices[:len(null_indices)//3], 'age'] = None
df.loc[null_indices[len(null_indices)//3:2*len(null_indices)//3], 'rating'] = None
df.loc[null_indices[2*len(null_indices)//3:], 'gender'] = None

# Save
output_path = os.path.join("data", "raw", "retail_transactions.csv")
df.to_csv(output_path, index=False)

print(f"\nDone! Dataset saved to: {output_path}")
print(f"Total records: {len(df):,}")
print(f"\nSample:")
print(df.head(3).to_string())
print(f"\nPrice type distribution:")
print(df['price_type_actual'].value_counts())
print(f"\nCategory distribution:")
print(df['product_category'].value_counts())