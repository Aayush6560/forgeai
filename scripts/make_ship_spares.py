"""Generate Demo B: ship-spares procurement (CSV catalogue + two supplier PDFs). Deterministic."""
import csv
import random
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

DOCS, META = Path("data/ship_spares"), Path("data/ship_spares_meta")
DOCS.mkdir(parents=True, exist_ok=True)
META.mkdir(parents=True, exist_ok=True)
rng = random.Random(7)

FAMILIES = [("FF", "Fuel filter", "Filters", 90), ("LF", "Lube oil filter", "Filters", 70),
            ("AF", "Air filter", "Filters", 55), ("FP", "Fuel injection pump", "Pumps", 2400),
            ("CP", "Cooling water pump", "Pumps", 1300), ("SP", "Sea water pump", "Pumps", 950),
            ("OS", "Oil seal", "Seals", 35), ("MS", "Mechanical seal", "Seals", 310),
            ("BR", "Roller bearing", "Bearings", 420), ("TB", "Thrust bearing", "Bearings", 880),
            ("VB", "Ball valve", "Valves", 260), ("VC", "Check valve", "Valves", 190),
            ("GH", "Cylinder head gasket", "Gaskets", 150), ("GE", "Exhaust gasket", "Gaskets", 65),
            ("EC", "Control relay", "Electrical", 48), ("EM", "Starter motor", "Electrical", 1750),
            ("TS", "Temperature sensor", "Sensors", 82), ("PS", "Pressure transmitter", "Sensors", 360)]
ENGINES = ["MAN B&W 6S50", "Wartsila 6L32", "Yanmar 6EY18"]
SUPPLIERS = {"NORD": 10, "PACM": 21}   # CSV lead times (days); the PDFs say something different on purpose

rows = []
for prefix, name, cat, base in FAMILIES:
    for k, engine in enumerate(ENGINES):
        sup = rng.choice(list(SUPPLIERS))
        rows.append({
            "part_no": f"{prefix}-{2201 + 9 * k}", "description": f"{name} for {engine}", "category": cat,
            "engine": engine, "unit_price_usd": round(base * rng.uniform(0.9, 1.25), 2),
            "stock_qty": rng.choice([0, 0, 3, 8, 12, 25, 40]), "min_order_qty": rng.choice([1, 1, 2, 5, 10]),
            "supplier": sup, "lead_time_days": SUPPLIERS[sup]})
with (DOCS / "spares_catalogue.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

TERMS = {
    "Supplier_Terms_Nordmarine.pdf": ("Nordmarine Supply AS: Standard Terms for Marine Spares", [
        ("1. Pricing and volume discounts", "Catalogue prices are in USD, ex-works. Orders of USD 5,000 to USD 19,999 receive a 3 percent discount. Orders of USD 20,000 or more receive a 6 percent discount. Discounts apply to the order value before freight."),
        ("2. Payment", "Invoices are payable net 30 days from the invoice date. A 2 percent early-payment discount applies when payment is received within 10 days."),
        ("3. Delivery", "Items shown in stock ship within 5 working days of order confirmation. Non-stock items are delivered within 21 calendar days. Delivery is FCA Bergen. Express handling is available for a surcharge of 15 percent of the order value."),
        ("4. Minimum order", "The minimum order value is USD 250 per order."),
        ("5. Returns", "Unused parts in original packaging may be returned within 30 days of delivery. A restocking fee of 12 percent applies."),
        ("6. Warranty", "Parts carry a warranty of 12 months from the delivery date against manufacturing defects.")]),
    "Supplier_Terms_Pacific_Marine_Supply.pdf": ("Pacific Marine Supply Ltd: Terms of Supply", [
        ("1. Pricing and volume discounts", "Prices are in USD, delivered to the nominated port. Orders of USD 10,000 to USD 29,999 receive a 4 percent discount. Orders of USD 30,000 or more receive an 8 percent discount."),
        ("2. Payment", "Invoices are payable net 45 days from the invoice date. No early-payment discount is offered."),
        ("3. Delivery", "Stock items ship within 7 working days. Non-stock items are delivered within 28 calendar days. An urgent delivery surcharge of 20 percent of the order value applies."),
        ("4. Minimum order", "The minimum order value is USD 400 per order."),
        ("5. Returns", "Unused parts may be returned within 45 days of delivery. A restocking fee of 10 percent applies."),
        ("6. Warranty", "Parts carry a warranty of 18 months from the delivery date.")])}
styles = getSampleStyleSheet()
for fname, (title, sections) in TERMS.items():
    story = [Paragraph(title, styles["Title"]), Spacer(1, 12)]
    for head, body in sections:
        story += [Paragraph(head, styles["Heading2"]), Paragraph(body, styles["BodyText"]), Spacer(1, 8)]
    SimpleDocTemplate(str(DOCS / fname), pagesize=A4).build(story)

(META / "brief.txt").write_text(
    "I need an assistant that helps our procurement team find spare parts, check unit prices and stock, "
    "calculate order totals including supplier discounts, and explain supplier payment and delivery terms. "
    "It should also tell them each supplier's credit rating.", encoding="utf-8")
(META / "TRAPS.md").write_text(
    "# Planted traps (developer notes, never given to the agent)\n"
    "- Lead times: the CSV says NORD parts take 10 days and PACM 21 days; the supplier PDFs say stock items ship in 5 / 7 working days and non-stock in 21 / 28 days. These disagree on purpose.\n"
    "- Near-duplicates: same part family for three engines (for example FF-2201 vs FF-2210 vs FF-2219) with similar descriptions.\n"
    "- Many parts have stock_qty 0.\n"
    "- Absent topic: supplier credit rating appears nowhere (the brief asks for it).\n"
    "- Needs computation: totals, discounts at tier thresholds, early-payment discount, surcharges.\n", encoding="utf-8")
print(len(rows), "catalogue rows; files in", DOCS)