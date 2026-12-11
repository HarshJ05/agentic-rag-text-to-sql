"""
Creates the sample data for the project.

1. data/shop.db     -> a SQLite database with sales data (structured data)
2. data/reviews.csv -> customer reviews (unstructured text)

The data is SYNTHETIC (made up) for a fictional beauty & personal care store.
A few realistic patterns are planted on purpose so the app has something to find:
  - Sunscreen sells most in March-May (summer).
  - Sunscreen reviews in the South complain about stickiness (humid weather).
  - Onion Hair Oil went out of stock in Delhi/Gurugram in July 2026, so sales dipped.
  - Pump bottles sometimes arrive broken or leaking.
  - Quick-commerce orders have smaller baskets but arrive fast.

Run:  python data/generate_data.py
"""

import csv
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

random.seed(42)  # same data every time you run it

DATA_DIR = Path(__file__).parent
DB_PATH = DATA_DIR / "shop.db"
REVIEWS_PATH = DATA_DIR / "reviews.csv"

# ---------------------------------------------------------------------------
# 1. Master data
# ---------------------------------------------------------------------------
# (product_id, name, category, price in Rs, cost in Rs)
PRODUCTS = [
    (1, "Vitamin C Face Wash 100ml", "Face Wash", 299, 90),
    (2, "Tea Tree Face Wash 100ml", "Face Wash", 279, 85),
    (3, "Ubtan Face Wash 100ml", "Face Wash", 289, 88),
    (4, "Ultra Light Sunscreen SPF 50 50g", "Sunscreen", 449, 140),
    (5, "Matte Gel Sunscreen SPF 50 50g", "Sunscreen", 499, 150),
    (6, "Onion Hair Oil 150ml", "Hair Oil", 419, 110),
    (7, "Onion Shampoo 250ml", "Shampoo", 399, 105),
    (8, "Rice Water Shampoo 250ml", "Shampoo", 379, 100),
    (9, "10% Niacinamide Serum 30ml", "Serum", 599, 160),
    (10, "Vitamin C Serum 30ml", "Serum", 649, 175),
    (11, "Oil-Free Moisturiser 80ml", "Moisturiser", 349, 95),
    (12, "Baby Lotion 200ml", "Baby Care", 329, 95),
    (13, "Baby Shampoo 200ml", "Baby Care", 299, 85),
    (14, "Beard Growth Oil 30ml", "Men's Grooming", 399, 100),
    (15, "Charcoal Face Wash for Men 100ml", "Men's Grooming", 299, 85),
]

# (city, region, weight = how many orders come from this city)
CITIES = [
    ("Delhi", "North", 14), ("Gurugram", "North", 7), ("Noida", "North", 6),
    ("Jaipur", "North", 4), ("Lucknow", "North", 4),
    ("Mumbai", "West", 13), ("Pune", "West", 7), ("Ahmedabad", "West", 5),
    ("Bengaluru", "South", 12), ("Chennai", "South", 8), ("Hyderabad", "South", 8),
    ("Kochi", "South", 4),
    ("Kolkata", "East", 7), ("Bhubaneswar", "East", 3), ("Patna", "East", 3),
]

# (channel, weight, average items per order)
CHANNELS = [
    ("Website", 22, 2.4),
    ("App", 18, 2.6),
    ("Marketplace", 30, 1.8),   # Amazon / Flipkart / Nykaa style
    ("Quick Commerce", 18, 1.3),  # Blinkit / Zepto / Instamart style
    ("Offline Retail", 12, 1.6),
]

START = date(2025, 10, 1)
END = date(2026, 9, 30)

# Products that sell more in some months (seasonality)
SEASON_BOOST = {
    "Sunscreen": {3: 2.2, 4: 2.6, 5: 2.4, 6: 1.6, 11: 0.5, 12: 0.4, 1: 0.5},
    "Moisturiser": {11: 1.6, 12: 1.9, 1: 1.8, 2: 1.3, 5: 0.7},
    "Baby Care": {},
    "Hair Oil": {7: 1.3, 8: 1.3},  # monsoon hair fall
}

# Onion Hair Oil (product 6) out of stock in Delhi + Gurugram in July 2026
STOCKOUT = {"product_id": 6, "cities": {"Delhi", "Gurugram"}, "month": (2026, 7)}


def weighted_choice(items, weight_index):
    weights = [item[weight_index] for item in items]
    return random.choices(items, weights=weights, k=1)[0]


# ---------------------------------------------------------------------------
# 2. Build the database
# ---------------------------------------------------------------------------
def build_database():
    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE products (
            product_id   INTEGER PRIMARY KEY,
            product_name TEXT NOT NULL,
            category     TEXT NOT NULL,
            price        REAL NOT NULL,   -- selling price in Rs (MRP after standard discount)
            unit_cost    REAL NOT NULL    -- cost to make one unit in Rs
        );

        CREATE TABLE customers (
            customer_id  INTEGER PRIMARY KEY,
            city         TEXT NOT NULL,
            region       TEXT NOT NULL,   -- North / South / East / West
            signup_date  TEXT NOT NULL    -- YYYY-MM-DD
        );

        CREATE TABLE orders (
            order_id     INTEGER PRIMARY KEY,
            customer_id  INTEGER NOT NULL REFERENCES customers(customer_id),
            order_date   TEXT NOT NULL,   -- YYYY-MM-DD
            channel      TEXT NOT NULL,   -- Website / App / Marketplace / Quick Commerce / Offline Retail
            city         TEXT NOT NULL,
            region       TEXT NOT NULL,
            payment_mode TEXT NOT NULL,   -- Prepaid / COD
            status       TEXT NOT NULL    -- Delivered / Returned / Cancelled
        );

        CREATE TABLE order_items (
            order_item_id INTEGER PRIMARY KEY,
            order_id      INTEGER NOT NULL REFERENCES orders(order_id),
            product_id    INTEGER NOT NULL REFERENCES products(product_id),
            quantity      INTEGER NOT NULL,
            unit_price    REAL NOT NULL,  -- price actually paid per unit (after discount)
            line_revenue  REAL NOT NULL   -- quantity * unit_price
        );

        CREATE TABLE inventory (
            product_id     INTEGER NOT NULL REFERENCES products(product_id),
            city           TEXT NOT NULL,  -- warehouse city
            stock_units    INTEGER NOT NULL,
            reorder_level  INTEGER NOT NULL,  -- reorder when stock falls below this
            last_updated   TEXT NOT NULL
        );
        """
    )

    cur.executemany("INSERT INTO products VALUES (?,?,?,?,?)", PRODUCTS)

    # Customers
    customers = []
    for cid in range(1, 4001):
        city, region, _ = weighted_choice(CITIES, 2)
        signup = START - timedelta(days=random.randint(0, 500)) + timedelta(days=random.randint(0, 300))
        customers.append((cid, city, region, signup.isoformat()))
    cur.executemany("INSERT INTO customers VALUES (?,?,?,?)", customers)

    # Orders + items
    order_id, item_id = 0, 0
    orders, items = [], []
    day = START
    while day <= END:
        # more orders on weekends and during the Diwali sale (Oct-Nov 2025)
        base = 26
        if day.weekday() >= 5:
            base += 6
        if date(2025, 10, 15) <= day <= date(2025, 11, 5):
            base += 15
        n_orders = max(5, int(random.gauss(base, 4)))

        for _ in range(n_orders):
            order_id += 1
            cust = random.choice(customers)
            channel, _, avg_items = weighted_choice(CHANNELS, 1)
            payment = "COD" if random.random() < (0.35 if channel in ("Website", "Marketplace") else 0.12) else "Prepaid"
            r = random.random()
            status = "Cancelled" if r < 0.04 else ("Returned" if r < (0.11 if payment == "COD" else 0.05) else "Delivered")
            orders.append((order_id, cust[0], day.isoformat(), channel, cust[1], cust[2], payment, status))

            n_items = max(1, int(round(random.gauss(avg_items, 0.6))))
            for _ in range(n_items):
                product = pick_product(day, cust[1])
                if product is None:
                    continue
                pid, _, _, price, _ = product
                qty = 1 if random.random() < 0.85 else 2
                discount = random.choice([0, 0, 0.1, 0.15, 0.2]) if channel == "Marketplace" else random.choice([0, 0, 0.05, 0.1])
                unit_price = round(price * (1 - discount), 2)
                item_id += 1
                items.append((item_id, order_id, pid, qty, unit_price, round(qty * unit_price, 2)))
        day += timedelta(days=1)

    cur.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?)", orders)
    cur.executemany("INSERT INTO order_items VALUES (?,?,?,?,?,?)", items)

    # Inventory snapshot (as of 30 Sep 2026)
    inventory = []
    warehouses = ["Delhi", "Mumbai", "Bengaluru", "Kolkata", "Hyderabad"]
    for pid, name, category, _, _ in PRODUCTS:
        for wh in warehouses:
            stock = random.randint(150, 2500)
            reorder = random.choice([300, 400, 500])
            # plant a few low-stock items
            if (pid == 5 and wh == "Bengaluru") or (pid == 9 and wh == "Delhi") or (pid == 6 and wh == "Delhi"):
                stock = random.randint(20, 120)
            inventory.append((pid, wh, stock, reorder, END.isoformat()))
    cur.executemany("INSERT INTO inventory VALUES (?,?,?,?,?)", inventory)

    conn.commit()
    conn.close()
    print(f"Database created: {DB_PATH}  ({order_id} orders, {item_id} order items)")


def pick_product(day, city):
    weights = []
    for pid, name, category, price, cost in PRODUCTS:
        w = 1.0
        w *= SEASON_BOOST.get(category, {}).get(day.month, 1.0)
        if (
            pid == STOCKOUT["product_id"]
            and city in STOCKOUT["cities"]
            and (day.year, day.month) == STOCKOUT["month"]
        ):
            w = 0.0  # out of stock -> cannot be ordered
        weights.append(w)
    if sum(weights) == 0:
        return None
    return random.choices(PRODUCTS, weights=weights, k=1)[0]


# ---------------------------------------------------------------------------
# 3. Reviews (unstructured text)
# ---------------------------------------------------------------------------
POSITIVE = {
    "Face Wash": [
        "Leaves my face fresh and clean without feeling stretchy.",
        "Lovely fragrance and a little goes a long way.",
        "My dull skin looks brighter after three weeks of use.",
        "Gentle enough for daily use, no breakouts so far.",
    ],
    "Sunscreen": [
        "No white cast at all, blends in within seconds.",
        "Lightweight and works well under makeup.",
        "Finally a sunscreen that doesn't make me look greasy in office.",
        "Good protection, I didn't tan on my Goa trip.",
    ],
    "Hair Oil": [
        "Hair fall has reduced noticeably after a month.",
        "Non-sticky and washes off easily.",
        "The smell is mild, not as strong as I expected from onion.",
    ],
    "Shampoo": [
        "My hair feels soft and less frizzy.",
        "Hair fall reduced after regular use with the oil.",
        "Lathers well and a small amount is enough.",
    ],
    "Serum": [
        "Dark spots visibly lighter after six weeks.",
        "Absorbs quickly, not sticky at all.",
        "Helped control oil and my pores look smaller.",
    ],
    "Moisturiser": [
        "Perfect for oily skin, keeps it hydrated without shine.",
        "Light gel texture, great for summer.",
    ],
    "Baby Care": [
        "Very gentle on my baby's skin, no rashes.",
        "Mild smell and no tears during bath time.",
        "Safe ingredients, pediatrician approved it too.",
    ],
    "Men's Grooming": [
        "Beard looks fuller and softer after regular use.",
        "Good cleanser for oily skin, removes dirt well.",
    ],
}

NEGATIVE = {
    "Face Wash": [
        "Makes my skin very dry after washing, had to use moisturiser immediately.",
        "Caused small breakouts on my chin.",
        "The fragrance is too strong for sensitive skin.",
    ],
    "Sunscreen": [
        "Leaves a white cast on my skin tone.",
        "Too expensive for such a small tube, finishes in three weeks.",
    ],
    "Hair Oil": [
        "Didn't see any change in hair fall after two months.",
        "Too sticky, needs two washes to remove.",
        "Strong onion smell stays in the hair.",
    ],
    "Shampoo": [
        "Made my scalp itchy and dry.",
        "Hair fall actually increased after switching to this.",
        "Too much fragrance, gives me a headache.",
    ],
    "Serum": [
        "Caused tingling and redness on first use.",
        "No visible results even after a month, overhyped.",
        "Pilling under sunscreen and makeup.",
    ],
    "Moisturiser": [
        "Too light for winter, my skin still feels dry.",
        "Breaks me out around the nose.",
    ],
    "Baby Care": [
        "Smell is stronger than other baby products.",
        "Lotion is a bit runny, spills easily.",
    ],
    "Men's Grooming": [
        "No beard growth even after six weeks.",
        "Oil is greasy and the dropper leaks.",
    ],
}

# Region-specific complaint planted on purpose
SOUTH_SUNSCREEN = [
    "Feels sticky and heavy in Chennai humidity, I start sweating within an hour.",
    "Too greasy for the humid weather here, melts off by noon.",
    "In Kochi weather this turns oily and sticky, not matte at all.",
    "Sticky feel in humid weather, have to blot my face again and again.",
]

PACKAGING_ISSUES = [
    "The pump broke on the second day.",
    "Bottle arrived leaking, half the product spilled in the box.",
    "Cap was loose and the product leaked during delivery.",
    "Packaging looked tampered, seal was broken.",
]

DELIVERY_PRAISE = [
    "Delivered in 12 minutes, super convenient.",
    "Got it the same evening I ordered.",
]

DELIVERY_COMPLAINTS = [
    "Delivery took 9 days, very late.",
    "Order was delayed twice without any update.",
]


def build_reviews():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        """
        SELECT o.order_id, o.order_date, o.channel, o.city, o.region, oi.product_id
        FROM orders o JOIN order_items oi ON o.order_id = oi.order_id
        WHERE o.status = 'Delivered'
        """
    ).fetchall()
    conn.close()

    products = {p[0]: p for p in PRODUCTS}
    sample = random.sample(rows, 900)
    reviews = []
    for i, (order_id, order_date, channel, city, region, pid) in enumerate(sample, start=1):
        _, name, category, _, _ = products[pid]

        # base sentiment: most reviews are positive
        p_negative = 0.25
        if category == "Sunscreen" and region == "South":
            p_negative = 0.65
        if pid == 9:  # niacinamide serum gets more irritation complaints
            p_negative = 0.40

        if random.random() < p_negative:
            if category == "Sunscreen" and region == "South" and random.random() < 0.75:
                text = random.choice(SOUTH_SUNSCREEN)
            elif random.random() < 0.18:
                text = random.choice(PACKAGING_ISSUES)
            elif channel in ("Website", "Marketplace") and random.random() < 0.12:
                text = random.choice(DELIVERY_COMPLAINTS)
            else:
                text = random.choice(NEGATIVE[category])
            rating = random.choice([1, 2, 2, 3])
        else:
            text = random.choice(POSITIVE[category])
            if channel == "Quick Commerce" and random.random() < 0.3:
                text += " " + random.choice(DELIVERY_PRAISE)
            rating = random.choice([4, 4, 5, 5, 5])

        review_date = date.fromisoformat(order_date) + timedelta(days=random.randint(3, 20))
        reviews.append(
            {
                "review_id": f"R{i:04d}",
                "order_id": order_id,
                "product_id": pid,
                "product_name": name,
                "category": category,
                "rating": rating,
                "review_text": text,
                "review_date": review_date.isoformat(),
                "channel": channel,
                "city": city,
                "region": region,
            }
        )

    with open(REVIEWS_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(reviews[0].keys()))
        writer.writeheader()
        writer.writerows(reviews)
    print(f"Reviews created: {REVIEWS_PATH}  ({len(reviews)} reviews)")


if __name__ == "__main__":
    build_database()
    build_reviews()
