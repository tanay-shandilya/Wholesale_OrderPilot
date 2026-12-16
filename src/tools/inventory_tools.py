import json
import math
from pathlib import Path
from typing import Dict, Any, List
from langchain_core.tools import tool

CATALOG_PATH = Path(__file__).resolve().parents[2] / "data" / "catalog.json"


def load_catalog() -> Dict[str, Dict[str, Any]]:
    """Loads catalog.json and indexes items by sku_id for O(1) lookup."""
    with open(CATALOG_PATH, "r", encoding="utf-8") as f:
        items = json.load(f)
    return {item["sku_id"].upper(): item for item in items}


def _compute_pricing_and_gst(sku: Dict[str, Any], qty: int) -> Dict[str, Any]:
    
    if qty<200:
        unit_price = float(sku['base_price'])
        price_rule = 'base_price'
    elif 200 <= qty < 1000:
        unit_price = float(sku["slab_price_200_plus"])
        price_rule = "slab_price_200_plus"
    else:
        unit_price = round(sku["slab_price_200_plus"] * 0.97, 2)
        price_rule = "slab + 3% volume discount"

    # 2. Determine GST rate (POL-3)
    gst_rate_pct = 12 if unit_price >= 1000 else 5

    # 3. Compute totals rounded to 2 decimal places
    taxable_value = round(unit_price * qty, 2)
    gst_amount = round(taxable_value * (gst_rate_pct / 100), 2)
    total_payable = round(taxable_value + gst_amount, 2)

    # 4. Return structured result
    return {
        "price_rule": price_rule,
        "unit_price": unit_price,
        "gst_rate_pct": gst_rate_pct,
        "taxable_value": taxable_value,
        "gst_amount": gst_amount,
        "total_payable": total_payable,
    }

    
@tool
def calculate_wholesale_quote(sku_id: str, requested_qty: int) -> Dict[str, Any]:
    """
    Validates stock, MOQ, and carton pack_size for a given SKU and quantity,
    and returns a deterministic wholesale quote or valid quantity corrections.
    """
    catalog = load_catalog()
    sku = catalog.get(sku_id.strip().upper())

    if not sku:
        return {"status": "not_found", "sku_id": sku_id}

    stock_qty = sku["stock_qty"]
    moq = sku["moq"]
    pack_size = sku["pack_size"]

    # Check 1 (POL-5): 
    if stock_qty == 0 or stock_qty < moq or requested_qty > stock_qty:
       return {"status": "insufficient_stock", "sku_id": sku["sku_id"], "stock_qty": stock_qty, "moq": moq, "fabric": sku["fabric"]}


    # Check 2 (POL-2): MOQ & Pack-Size Multiples
    if requested_qty < moq or (requested_qty % pack_size != 0):
        candidates = []
        if requested_qty < moq:
            # Nearest valid multiple at or above MOQ
            min_valid = math.ceil(moq / pack_size) * pack_size
            candidates.append(min_valid)
        else:
            lower_qty = (requested_qty // pack_size) * pack_size
            higher_qty = math.ceil(requested_qty / pack_size) * pack_size
            candidates.extend([lower_qty, higher_qty])

        valid_options = [
            {
                "sku_id": sku["sku_id"],
                "quantity": opt_qty,
                **_compute_pricing_and_gst(sku, opt_qty),
            }
            for opt_qty in dict.fromkeys(candidates)  # preserves order, removes duplicates
            if moq <= opt_qty <= stock_qty
        ]

        return {
            "status": "pack_or_moq_violation",
            "sku_id": sku["sku_id"],
            "requested_quantity": requested_qty,
            "moq": moq,
            "pack_size": pack_size,
            "valid_options": valid_options,
        }
    
    return {"status": "valid_quote", "sku_id": sku["sku_id"], "title": sku["title"], "fabric": sku["fabric"], "quantity": requested_qty, **_compute_pricing_and_gst(sku, requested_qty)}

@tool
def find_substitutes(sku_id: str) -> List[Dict[str, Any]]:
    """
    Finds in-stock catalog alternatives matching the requested SKU's season_tags
    or category (POL-5 substitution rule).
    """
    catalog = load_catalog()
    target = catalog.get(sku_id.strip().upper())
    if not target:
        return []

    target_tags = set(target.get("season_tags", []))
    matches = []
    for item in catalog.values():
        if item["sku_id"] == target["sku_id"]:
            continue
        if item["stock_qty"] < item["moq"]:
            continue
        shared_tags = target_tags.intersection(item.get("season_tags", []))
        if shared_tags or item["category"] == target["category"]:
            matches.append({
                "sku_id": item["sku_id"],
                "title": item["title"],
                "category": item["category"],
                "fabric": item["fabric"],
                "base_price": item["base_price"],
                "slab_price_200_plus": item["slab_price_200_plus"],
                "moq": item["moq"],
                "pack_size": item["pack_size"],
                "stock_qty": item["stock_qty"],
                "shared_tags": sorted(shared_tags),
            })

    # Prioritize items with more overlapping season_tags (e.g., "wedding", "festive")
    matches.sort(key=lambda x: len(x["shared_tags"]), reverse=True)
    return matches[:3]

INVENTORY_TOOLS = [calculate_wholesale_quote, find_substitutes]

if __name__ == "__main__":
    # Quick verification against golden_eval_2.json cases
    print("EVAL-01 (KRT-202, 250):", calculate_wholesale_quote.invoke({"sku_id": "KRT-202", "requested_qty": 250}))
    print("EVAL-04 (JKT-302, 24):", calculate_wholesale_quote.invoke({"sku_id": "JKT-302", "requested_qty": 24}))
    print("EVAL-05 (TRK-401, 650):", calculate_wholesale_quote.invoke({"sku_id": "TRK-401", "requested_qty": 650}))
    print("EVAL-08 (LGG-507, 1200):", calculate_wholesale_quote.invoke({"sku_id": "LGG-507", "requested_qty": 1200}))
    print("EVAL-03 Substitutes (DUP-301):", find_substitutes.invoke({"sku_id": "DUP-301"}))