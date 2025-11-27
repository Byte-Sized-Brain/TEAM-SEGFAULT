"""Create a sample SQLite database `data.db` for testing the analyzer.
Generates a simple sales table with dates, amounts, categories, and a customers table.
"""
import sqlite3
import random
from datetime import datetime, timedelta

DB_NAME = "data.db"

def create_db(path=DB_NAME):
    conn = sqlite3.connect(path)
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS customers (
        id INTEGER PRIMARY KEY,
        name TEXT,
        region TEXT
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS sales (
        id INTEGER PRIMARY KEY,
        customer_id INTEGER,
        sale_date TEXT,
        category TEXT,
        amount REAL,
        FOREIGN KEY(customer_id) REFERENCES customers(id)
    )
    """)

    # populate customers
    regions = ["North", "South", "East", "West"]
    customers = [(f"Customer {i}", random.choice(regions)) for i in range(1, 21)]
    cur.executemany("INSERT INTO customers (name, region) VALUES (?, ?)", customers)

    # populate sales
    categories = ["Software", "Hardware", "Services"]
    start = datetime.now() - timedelta(days=365)
    sales = []
    for i in range(1, 501):
        cust_id = random.randint(1, 20)
        dt = start + timedelta(days=random.randint(0, 365))
        cat = random.choice(categories)
        amount = round(random.uniform(50, 5000), 2)
        sales.append((cust_id, dt.strftime("%Y-%m-%d"), cat, amount))

    cur.executemany("INSERT INTO sales (customer_id, sale_date, category, amount) VALUES (?, ?, ?, ?)", sales)

    conn.commit()
    conn.close()
    print(f"Created sample database at {path}")

if __name__ == '__main__':
    create_db()
