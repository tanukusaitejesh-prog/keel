"""Create the runtime schema and the sample shop database with its analyst role.

    DATABASE_URL=postgres://postgres@localhost:5432/keel python scripts/seed.py
"""
from keel.agents.shop_data import seed_shop
from keel.db import connect, load_env, migrate, run


async def main() -> None:
    load_env()
    db = await connect()
    await migrate(db)
    print("seeded shop:", await seed_shop(db))
    await db.close()


if __name__ == "__main__":
    run(main())
