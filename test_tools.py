"""
test_tools.py - Step 4 test: run the agent's tools on the 6 test wines.

No API key or photos needed: the label facts come from data/test_wines.csv,
standing in for what Gemma would read from a photo.

Usage (virtual environment active):
    python test_tools.py
"""
import csv

from wine_agent import (
    LabelData, calculate_max_ex_cellar_price, calculate_shelf_price, check_label_compliance,
)


def row_to_label(row: dict) -> dict:
    """Convert a CSV row (all text) into label facts; empty cells become None (unknown)."""
    fields = LabelData.model_fields.keys()
    label = {}
    for key in fields:
        value = row.get(key, "").strip()
        if value == "":
            label[key] = None
        elif value.lower() in ("true", "false"):
            label[key] = value.lower() == "true"
        else:
            label[key] = value
    return LabelData.model_validate(label).model_dump()   # validates and converts types


if __name__ == "__main__":
    with open("data/test_wines.csv", newline="", encoding="utf-8") as f:
        wines = list(csv.DictReader(f))

    for row in wines:
        label = row_to_label(row)
        print("=" * 80)
        print(f"{row['wine_id']}: {label['wine_name'] or '(unreadable)'}  -  {row['scenario_note']}")

        report = check_label_compliance(label)
        print(f"  LABEL: {report['overall']}  {report['counts']}")
        for f in report["findings"]:
            if f["status"] != "PASS":
                print(f"    [{f['status']}] {f['rule']}: {f['detail']}")

        if label["abv_percent"] and label["style"] and row["ex_cellar_zar"]:
            price = calculate_shelf_price(float(row["ex_cellar_zar"]), label["style"],
                                          label["abv_percent"], label["volume_ml"])
            print(f"  PRICE: est. shelf EUR {price['estimated_shelf_price_eur']}"
                  f" (legal minimum EUR {price['minimum_legal_price_eur']})"
                  f"  excise EUR {price['breakdown_eur']['excise_duty_eur']}")
            target = calculate_max_ex_cellar_price(float(row["target_shelf_price_eur"]), label["style"],
                                                   label["abv_percent"], label["volume_ml"])
            flag = "  <-- BELOW LEGAL MINIMUM" if target["target_below_minimum_price"] else ""
            print(f"  TARGET EUR {row['target_shelf_price_eur']}: max cellar price "
                  f"ZAR {target['max_ex_cellar_zar']}{flag}")
        else:
            print("  PRICE: skipped - style or alcohol % unknown, so tax cannot be calculated.")
