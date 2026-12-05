"""Check that two databases hold an identical shop schema, row for row (for example the shop
seeded by the TypeScript seed and the one seeded by this package).

    python scripts/compare_shop.py postgres://.../keel postgres://.../keel_py
"""
import sys

from keel.db import connect, run

TABLES = {"customers": "id", "products": "id", "orders": "id", "order_items": "order_id, product_id"}


async def digest(url: str) -> dict[str, tuple[int, str]]:
    db = await connect(url, max_size=2)
    out = {}
    for t, key in TABLES.items():
        row = await db.fetchrow(f"SELECT count(*)::int AS n, md5(string_agg(x::text, ',' ORDER BY {key})) AS h FROM shop.{t} x")
        out[t] = (row["n"], row["h"])
    await db.close()
    return out


async def main() -> int:
    a, b = await digest(sys.argv[1]), await digest(sys.argv[2])
    same = True
    for t in TABLES:
        ok = a[t] == b[t]
        same &= ok
        print(f"{t:12} rows {a[t][0]:>5} vs {b[t][0]:>5}  md5 {a[t][1][:12]} vs {b[t][1][:12]}  {'IDENTICAL' if ok else 'DIFFERENT'}")
    print("SHOP DATA IDENTICAL" if same else "SHOP DATA DIFFERS")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(run(main()))
