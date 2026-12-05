"""Deterministic synthetic e-commerce dataset in schema `shop`, plus a SELECT-only role the
analyst agent's queries run as. No real people.

Port of server/src/agents/shop-data.ts: the same generator, random number sequence and draw
order, so it produces the same rows as the TypeScript seed (scripts/compare_shop.py checks).
"""
from __future__ import annotations

import math
import os
from datetime import date, timedelta

from psycopg import sql as pgsql

from ..db import Db


def analyst_password() -> str:
    return os.environ.get("ANALYST_DB_PASSWORD", "keel_analyst_local")


FIRST = ["Aarav", "Diya", "Kabir", "Meera", "Rohan", "Ananya", "Vihaan", "Isha", "Arjun", "Saanvi", "Liam", "Emma", "Noah", "Olivia", "Lucas", "Mia", "Yuki", "Hana", "Mateo", "Sofia", "Omar", "Layla", "Chen", "Wei", "Amara", "Kofi"]
LAST = ["Sharma", "Iyer", "Reddy", "Nair", "Gupta", "Menon", "Smith", "Brown", "Garcia", "Muller", "Tanaka", "Sato", "Silva", "Rossi", "Haddad", "Okafor", "Li", "Zhang", "Kim", "Dubois"]
COUNTRIES = [("India", 34), ("United States", 22), ("United Kingdom", 11), ("Germany", 9), ("Japan", 8), ("Brazil", 7), ("France", 5), ("Nigeria", 4)]
CATEGORIES = [("Electronics", (80, 900)), ("Home & Kitchen", (15, 220)), ("Books", (8, 45)), ("Sports", (12, 300)), ("Beauty", (6, 80)), ("Toys", (10, 120))]
ADJ = ["Pro", "Classic", "Smart", "Eco", "Ultra", "Mini", "Deluxe", "Prime"]
NOUN = {
    "Electronics": ["Headphones", "Monitor", "Keyboard", "Speaker", "Tablet", "Camera", "Router"],
    "Home & Kitchen": ["Blender", "Kettle", "Pan Set", "Lamp", "Knife Set", "Toaster"],
    "Books": ["Cookbook", "Novel", "Atlas", "Biography", "Workbook"],
    "Sports": ["Yoga Mat", "Dumbbells", "Racket", "Bike Helmet", "Running Shoes"],
    "Beauty": ["Face Serum", "Shampoo", "Sunscreen", "Lip Balm"],
    "Toys": ["Puzzle", "Robot Kit", "Board Game", "Plush Bear"],
}


def _rng(seed: int):
    def r() -> float:
        nonlocal seed
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        return seed / 2**32

    return r


def _js_round(x: float) -> float:
    """JavaScript Math.round for non-negative numbers."""
    return math.floor(x + 0.5)


def generate() -> tuple[list[tuple], list[tuple], list[tuple], list[tuple]]:
    r = _rng(2026)

    def pick(a):
        return a[math.floor(r() * len(a))]

    def weighted(a):
        total = sum(w for _, w in a)
        x = r() * total
        for v, w in a:
            x -= w
            if x < 0:
                return v
        return a[0][0]

    def day(start: date, end: date) -> date:
        return start + timedelta(days=math.floor(r() * (end - start).days))

    customers = []
    for i in range(1, 401):
        name = f"{pick(FIRST)} {pick(LAST)}"
        country = weighted(COUNTRIES)
        segment = "business" if r() < 0.22 else "consumer"
        customers.append((i, name, country, segment, day(date(2024, 1, 1), date(2026, 6, 1))))

    products = []
    pid = 1
    for cat, (lo, hi) in CATEGORIES:
        n = 10 if cat == "Electronics" else 8
        for k in range(n):
            price = _js_round((lo + r() * (hi - lo)) * 100) / 100
            name = f"{pick(ADJ)} {pick(NOUN[cat])} {chr(65 + k)}"
            products.append((pid, name, cat, price))
            pid += 1

    # The last product of every category is never sold.
    sellable = [p for i, p in enumerate(products) if i + 1 < len(products) and products[i + 1][2] == p[2]]
    orders = []
    items = []
    for o in range(1, 3201):
        cust = 1 + math.floor(math.pow(r(), 1.6) * 400)  # some customers buy much more
        d = day(date(2025, 1, 1), date(2026, 7, 1))
        if d.month in (11, 12) and r() < 0.15:
            continue  # keep holiday spike modest but present
        status = "returned" if r() < 0.07 else "cancelled" if r() < 0.04 else "completed"
        orders.append((o, cust, d, status, weighted([("web", 5), ("mobile", 4), ("store", 2)])))
        n = 1 + math.floor(r() * r() * 4)
        used: set[int] = set()
        for _ in range(n):
            p = pick(sellable)
            if p[0] in used:
                continue
            used.add(p[0])
            discount = 0.9 if r() < 0.2 else 1
            qty = 1 + math.floor(r() * r() * 3)
            items.append((o, p[0], qty, f"{_js_round(p[3] * discount * 100) / 100:.2f}"))
    return customers, products, orders, items


async def seed_shop(db: Db) -> dict[str, int]:
    customers, products, orders, items = generate()
    async with db.transaction() as tx:
        await tx.execute("DROP SCHEMA IF EXISTS shop CASCADE")
        await tx.execute("CREATE SCHEMA shop")
        for stmt in [
            "CREATE TABLE shop.customers (id int PRIMARY KEY, name text NOT NULL, country text NOT NULL, segment text NOT NULL, signup_date date NOT NULL)",
            "CREATE TABLE shop.products (id int PRIMARY KEY, name text NOT NULL, category text NOT NULL, price numeric(10,2) NOT NULL)",
            "CREATE TABLE shop.orders (id int PRIMARY KEY, customer_id int NOT NULL REFERENCES shop.customers(id), order_date date NOT NULL, status text NOT NULL, channel text NOT NULL)",
            "CREATE TABLE shop.order_items (order_id int NOT NULL REFERENCES shop.orders(id), product_id int NOT NULL REFERENCES shop.products(id), quantity int NOT NULL, unit_price numeric(10,2) NOT NULL, PRIMARY KEY (order_id, product_id))",
            "COMMENT ON TABLE shop.customers IS 'One row per customer account.'",
            "COMMENT ON COLUMN shop.customers.segment IS 'consumer or business'",
            "COMMENT ON TABLE shop.products IS 'Catalog. price is the current list price.'",
            "COMMENT ON TABLE shop.orders IS 'One row per order. Only status = completed counts toward revenue; returned and cancelled orders do not.'",
            "COMMENT ON COLUMN shop.orders.status IS 'completed, returned or cancelled'",
            "COMMENT ON COLUMN shop.orders.channel IS 'web, mobile or store'",
            "COMMENT ON TABLE shop.order_items IS 'Line items. Revenue of a line = quantity * unit_price (the price actually charged).'",
        ]:
            await tx.execute(stmt)
        cur = tx.conn.cursor()
        await cur.executemany("INSERT INTO shop.customers VALUES (%s, %s, %s, %s, %s)", customers)
        await cur.executemany("INSERT INTO shop.products VALUES (%s, %s, %s, %s)", products)
        await cur.executemany("INSERT INTO shop.orders VALUES (%s, %s, %s, %s, %s)", orders)
        await cur.executemany("INSERT INTO shop.order_items VALUES (%s, %s, %s, %s::numeric)", items)

        # A separate LOGIN role: the analyst's sessions start unprivileged, so there is no more
        # powerful role they could SET ROLE back to.
        exists = await tx.fetchrow("SELECT 1 AS x FROM pg_roles WHERE rolname = 'keel_analyst'")
        verb = "ALTER" if exists else "CREATE"
        await tx.execute(
            pgsql.SQL("{} ROLE keel_analyst LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT PASSWORD {}").format(
                pgsql.SQL(verb), pgsql.Literal(analyst_password())
            )
        )
        for stmt in [
            "REVOKE ALL ON SCHEMA public FROM keel_analyst",
            "GRANT USAGE ON SCHEMA shop TO keel_analyst",
            "GRANT SELECT ON ALL TABLES IN SCHEMA shop TO keel_analyst",
            "ALTER ROLE keel_analyst SET search_path = shop",
            "ALTER ROLE keel_analyst SET statement_timeout = '5s'",
            "ALTER ROLE keel_analyst SET timezone = 'UTC'",
            "ALTER ROLE keel_analyst SET default_transaction_read_only = on",
        ]:
            await tx.execute(stmt)
    return {"customers": len(customers), "products": len(products), "orders": len(orders), "order_items": len(items)}
