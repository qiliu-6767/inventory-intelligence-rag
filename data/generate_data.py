"""Generate synthetic SKU-level inventory and sales records.

The dataset is intentionally realistic enough for a RAG demo while staying
fully synthetic. It can scale from a tiny local smoke-test file to millions of
rows by increasing --records.
"""

from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path


CATEGORIES = {
    "Electronics": {
        "subcategories": ["Headphones", "Chargers", "Smart Home", "Tablets"],
        "brands": ["Northbyte", "VoltEdge", "Auralink", "HomePulse"],
        "price": (18.0, 420.0),
    },
    "Apparel": {
        "subcategories": ["Outerwear", "Athleisure", "Footwear", "Basics"],
        "brands": ["UrbanThread", "PeakForm", "CottonBay", "StrideLab"],
        "price": (9.0, 180.0),
    },
    "Grocery": {
        "subcategories": ["Beverages", "Snacks", "Pantry", "Breakfast"],
        "brands": ["HarvestWay", "DailyCrate", "GreenFork", "MorningCo"],
        "price": (2.5, 45.0),
    },
    "Home": {
        "subcategories": ["Kitchen", "Storage", "Bedding", "Cleaning"],
        "brands": ["Nestory", "BrightRoom", "PureNest", "CookLane"],
        "price": (5.0, 260.0),
    },
    "Beauty": {
        "subcategories": ["Skincare", "Haircare", "Fragrance", "Cosmetics"],
        "brands": ["GlowTheory", "LumaSkin", "SatinRoot", "AuraLab"],
        "price": (6.0, 120.0),
    },
}

REGIONS = ["Northeast", "Southeast", "Midwest", "Southwest", "West"]
SUPPLIERS = ["Apex Supply", "BlueHarbor Logistics", "CedarWorks", "NimblePack", "PrimeRoute"]


@dataclass(frozen=True)
class SkuProfile:
    sku: str
    product_name: str
    category: str
    subcategory: str
    brand: str
    supplier: str
    unit_price: float
    margin_pct: float
    base_daily_demand: float
    reorder_point: int
    lead_time_days: int


def build_catalog(num_skus: int, rng: random.Random) -> list[SkuProfile]:
    catalog: list[SkuProfile] = []
    categories = list(CATEGORIES)

    for idx in range(1, num_skus + 1):
        category = rng.choice(categories)
        spec = CATEGORIES[category]
        subcategory = rng.choice(spec["subcategories"])
        brand = rng.choice(spec["brands"])
        low_price, high_price = spec["price"]
        unit_price = round(rng.uniform(low_price, high_price), 2)
        base_demand = rng.uniform(3.0, 55.0)
        lead_time = rng.randint(3, 21)
        reorder_point = int(base_demand * lead_time * rng.uniform(0.8, 1.4))
        product_name = f"{brand} {subcategory} {idx:04d}"

        catalog.append(
            SkuProfile(
                sku=f"SKU-{idx:06d}",
                product_name=product_name,
                category=category,
                subcategory=subcategory,
                brand=brand,
                supplier=rng.choice(SUPPLIERS),
                unit_price=unit_price,
                margin_pct=round(rng.uniform(0.18, 0.64), 3),
                base_daily_demand=base_demand,
                reorder_point=max(reorder_point, 5),
                lead_time_days=lead_time,
            )
        )

    return catalog


def seasonal_multiplier(day: date, category: str) -> float:
    month = day.month
    if category == "Apparel" and month in {3, 4, 9, 10, 11}:
        return 1.25
    if category == "Electronics" and month in {11, 12, 1}:
        return 1.45
    if category == "Grocery" and month in {6, 7, 8, 12}:
        return 1.18
    if category == "Home" and month in {1, 4, 5, 9}:
        return 1.22
    if category == "Beauty" and month in {2, 5, 12}:
        return 1.3
    return 1.0


def demand_note(stockout_flag: bool, on_hand: int, reorder_point: int, days_of_supply: float, promo: bool) -> str:
    if stockout_flag:
        return "stockout event; lost sales likely; urgent replenishment needed"
    if on_hand <= reorder_point:
        return "low stock risk; reorder point breached; prioritize replenishment"
    if days_of_supply < 7:
        return "fast moving item with less than one week of supply"
    if days_of_supply > 60:
        return "slow moving item; excess inventory risk"
    if promo:
        return "promotion period; demand uplift observed"
    return "normal inventory position"


def generate_rows(
    records: int,
    catalog: list[SkuProfile],
    stores: int,
    start_date: date,
    days: int,
    rng: random.Random,
):
    for _ in range(records):
        sku = rng.choice(catalog)
        current_date = start_date + timedelta(days=rng.randrange(days))
        region = rng.choice(REGIONS)
        store_id = f"STORE-{rng.randint(1, stores):04d}"
        promo = rng.random() < 0.13
        multiplier = seasonal_multiplier(current_date, sku.category) * (1.35 if promo else 1.0)
        demand = max(0.2, sku.base_daily_demand * multiplier * rng.uniform(0.55, 1.65))
        units_sold = int(rng.gauss(demand, max(1.0, demand * 0.22)))
        units_sold = max(units_sold, 0)

        safety_stock = sku.reorder_point * rng.uniform(0.35, 2.8)
        on_hand = int(max(0, rng.gauss(safety_stock, max(4.0, sku.reorder_point * 0.55))))
        stockout_flag = on_hand == 0 or (on_hand < max(2, units_sold * 0.25) and rng.random() < 0.4)
        if stockout_flag:
            units_sold = min(units_sold, max(on_hand, 1))

        inbound_qty = 0
        if on_hand <= sku.reorder_point and rng.random() < 0.72:
            inbound_qty = int(sku.base_daily_demand * sku.lead_time_days * rng.uniform(1.0, 2.4))

        revenue = round(units_sold * sku.unit_price, 2)
        days_of_supply = round(on_hand / max(sku.base_daily_demand, 1.0), 1)
        sell_through_rate = round(units_sold / max(units_sold + on_hand, 1), 4)
        inventory_turnover = round((units_sold * 365) / max(on_hand, 1), 2)

        yield {
            "date": current_date.isoformat(),
            "sku": sku.sku,
            "product_name": sku.product_name,
            "category": sku.category,
            "subcategory": sku.subcategory,
            "brand": sku.brand,
            "store_id": store_id,
            "region": region,
            "supplier": sku.supplier,
            "unit_price": f"{sku.unit_price:.2f}",
            "units_sold": units_sold,
            "revenue": f"{revenue:.2f}",
            "on_hand": on_hand,
            "reorder_point": sku.reorder_point,
            "lead_time_days": sku.lead_time_days,
            "inbound_qty": inbound_qty,
            "stockout_flag": stockout_flag,
            "promo_flag": promo,
            "sell_through_rate": f"{sell_through_rate:.4f}",
            "days_of_supply": f"{days_of_supply:.1f}",
            "inventory_turnover": f"{inventory_turnover:.2f}",
            "margin_pct": f"{sku.margin_pct:.3f}",
            "record_note": demand_note(stockout_flag, on_hand, sku.reorder_point, days_of_supply, promo),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic inventory and sales records.")
    parser.add_argument("--output", default="data/raw/inventory_sales.csv", help="CSV output path.")
    parser.add_argument("--records", type=int, default=10_000, help="Number of rows to generate.")
    parser.add_argument("--skus", type=int, default=500, help="Number of unique synthetic SKUs.")
    parser.add_argument("--stores", type=int, default=80, help="Number of stores.")
    parser.add_argument("--days", type=int, default=365, help="Number of historical days.")
    parser.add_argument("--start-date", default="2025-01-01", help="Start date in YYYY-MM-DD format.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for repeatable data.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    start_date = date.fromisoformat(args.start_date)
    catalog = build_catalog(args.skus, rng)

    fieldnames = [
        "date",
        "sku",
        "product_name",
        "category",
        "subcategory",
        "brand",
        "store_id",
        "region",
        "supplier",
        "unit_price",
        "units_sold",
        "revenue",
        "on_hand",
        "reorder_point",
        "lead_time_days",
        "inbound_qty",
        "stockout_flag",
        "promo_flag",
        "sell_through_rate",
        "days_of_supply",
        "inventory_turnover",
        "margin_pct",
        "record_note",
    ]

    with output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            generate_rows(
                records=args.records,
                catalog=catalog,
                stores=args.stores,
                start_date=start_date,
                days=args.days,
                rng=rng,
            )
        )

    print(f"Wrote {args.records:,} records to {output}")


if __name__ == "__main__":
    main()
