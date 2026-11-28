# Planted traps (developer notes, never given to the agent)
- Lead times: the CSV says NORD parts take 10 days and PACM 21 days; the supplier PDFs say stock items ship in 5 / 7 working days and non-stock in 21 / 28 days. These disagree on purpose.
- Near-duplicates: same part family for three engines (for example FF-2201 vs FF-2210 vs FF-2219) with similar descriptions.
- Many parts have stock_qty 0.
- Absent topic: supplier credit rating appears nowhere (the brief asks for it).
- Needs computation: totals, discounts at tier thresholds, early-payment discount, surcharges.
