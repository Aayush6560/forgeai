# Requirements

## Scope
Provide procurement team with information on spare parts, unit prices, stock levels, order totals, supplier payment and delivery terms, and supplier credit ratings.

## Audience
Procurement team

## Tone
Professional and informative

## Must answer
- spare parts
- unit prices and stock
- order totals
- supplier payment terms
- supplier discounts
- delivery terms
- pricing and discounts

## Must refuse
- legal advice
- supplier credit rating

## Assumptions
- The assistant will use the provided supplier terms documents and spare parts catalogue to fulfill the request.

## Open gaps
- Determine if there are any specific suppliers or parts the assistant should prioritize based on the procurement team's needs.
- Only part of 'supplier payment terms' is supported by the available documents.
- Brief asks for 'supplier credit rating' but the documents contain no supporting information
- Only part of 'supplier discounts' is supported by the available documents.
- Only part of 'delivery terms' is supported by the available documents.

## Clarification answers
- None

## Groundability
- **spare parts** — SUPPORTED: A sufficiently relevant retrieved sentence states a concrete fact and matches the topic's key content words. Evidence: spares_catalogue.csv: part_no: GE-2201; description: Exhaust gasket for MAN B&W 6S50; category: Gaskets; engine: MAN B&W 6S50; unit_price_usd: 80.9; stock_qty: 8; min_order_qty: 1; supplier: NORD; lead_time_days: 10
- **unit prices and stock** — SUPPORTED: A sufficiently relevant retrieved sentence states a concrete fact and matches the topic's key content words. Evidence: spares_catalogue.csv: part_no: TS-2219; description: Temperature sensor for Yanmar 6EY18; category: Sensors; engine: Yanmar 6EY18; unit_price_usd: 101.88; stock_qty: 40; min_order_qty: 1; supplier: PACM; lead_time_days: 21
- **order totals** — SUPPORTED: computation capability (needs a calculator tool, not document text) Evidence: (none)
- **supplier payment terms** — PARTIAL: All distinctive topic terms occur in the full document corpus, but no retrieved sentence was verified. Evidence: Pacific Marine Supply Ltd: Terms of Supply 1.
- **supplier credit rating** — UNSUPPORTED: Terms 'credit', 'rat' do not occur in any document. Evidence: (none)
- **supplier discounts** — PARTIAL: All distinctive topic terms occur in the full document corpus, but no retrieved sentence was verified. Evidence: Discounts apply to the order value before freight.
- **delivery terms** — PARTIAL: All distinctive topic terms occur in the full document corpus, but no retrieved sentence was verified. Evidence: Pacific Marine Supply Ltd: Terms of Supply 1.
- **pricing and discounts** — SUPPORTED: A sufficiently relevant retrieved sentence states a concrete fact and matches the topic's key content words. Evidence: Pricing and volume discounts Prices are in USD, delivered to the nominated port.
