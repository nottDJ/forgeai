# Synthesis prompts for the demo document sets

All demo documents are **LLM-synthesized and fictional** ("Bluefin Shipmanagement Pvt. Ltd." and its suppliers
do not exist). The text was produced by an LLM from the prompts below, reviewed by hand for internal
consistency (numbers that must agree across documents), and frozen into `make_docs.py`, which renders the
PDFs/CSV deterministically. Re-running `python demos/synthesis/make_docs.py` rebuilds the exact same files.

Each set deliberately leaves out one thing its brief asks for, so the groundability guard has a real gap to catch.

---

## Demo 1: HR policy assistant (3 PDFs)

> Write three internal HR policy documents for a fictional Indian ship-management company,
> "Bluefin Shipmanagement Pvt. Ltd.", covering **shore staff only** (offices in Mumbai, Chennai and Kochi).
> 1. *Leave Policy (HR-POL-03)*: annual, sick, casual, maternity, paternity, bereavement, compensatory off,
>    carry-forward and encashment rules, probation restrictions, how to apply in the HRMS ("PeopleDeck").
> 2. *Travel & Expense Policy (FIN-HR-07)*: travel class by grade, per diems (metro / non-metro / international),
>    hotel caps, vessel-attendance allowance, local conveyance, advances, claim deadlines and approval levels.
> 3. *Working Hours, Hybrid Work & Grievance Policy (HR-POL-05)*: core hours, hybrid eligibility and limits,
>    internet reimbursement, the 24x7 fleet operations desk night-shift allowance, grievance and POSH process.
> Use concrete numbers (days, INR amounts, deadlines) in numbered sections, 500-800 words per document.
> Do NOT include anything about salary structure, payroll dates or income-tax deductions.

## Demo 2: Ship-spares procurement assistant (1 CSV + 3 PDFs)

> Create a spare-parts catalogue CSV for the same fictional company's fleet with 48 rows and columns
> `part_no, description, equipment, maker, maker_ref, unit, unit_price_usd, supplier_id, lead_time_days,
> min_order_qty, criticality`. Equipment: main engine, auxiliary engine, purifier, air compressor,
> ballast pump, steering gear, oily water separator, boiler. Makers must be fictional (no real OEM names).
> Then write three PDFs:
> 1. *Supplier terms, MarineTech Spares FZE (SUP-A, Dubai)*: payment terms, volume discount tiers,
>    delivery terms, urgent-dispatch surcharge, warranty, returns.
> 2. *Supplier terms, Kochi Marine Engineering Supplies (SUP-B)*: same headings, different numbers,
>    an early-payment discount and a minimum order value.
> 3. *Technical Purchasing Procedure TP-04*: approval thresholds by order value, number of quotations,
>    emergency purchases, criticality-A spares, lead-time buffer before vessel ETA, the requisition system ("ShipPal").
> Do NOT include any on-board stock levels or inventory counts per vessel.

## Unseen-brief smoke test (folder `demos/voyage_weather`)

> Write a short fictional "Passage Planning Guidelines" document for a ship-management company:
> weather routing thresholds (wind, wave height), when to inform the office, and port arrival checklists.
