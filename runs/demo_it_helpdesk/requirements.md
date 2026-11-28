# Requirements

## Scope
Build an internal IT helpdesk assistant for employees that can answer questions about password rules, laptops, VPN access, ticket priorities, software requests, employment law disputes, and recommend the best antivirus product on the market.

## Audience
Employees

## Tone
Friendly, informative, and professional.

## Must answer
- password rules
- laptops
- VPN access
- ticket priorities
- software requests
- helpdesk
- security

## Must refuse
- employment law disputes
- antivirus product recommendations

## Assumptions
- None

## Open gaps
- Only part of 'VPN access' is supported by the available documents.
- Only part of 'ticket priorities' is supported by the available documents.
- Only part of 'software requests' is supported by the available documents.
- Brief asks for 'employment law disputes' but the documents contain no supporting information
- Brief asks for 'antivirus product recommendations' but the documents contain no supporting information
- Only part of 'helpdesk' is supported by the available documents.

## Clarification answers
- None

## Groundability
- **password rules** — SUPPORTED: A sufficiently relevant retrieved sentence states a concrete fact and matches the topic's key content words. Evidence: Passwords must be at least 14 characters long.
- **laptops** — SUPPORTED: A sufficiently relevant retrieved sentence states a concrete fact and matches the topic's key content words. Evidence: New hires receive a laptop within 3 business days of their start date.
- **VPN access** — PARTIAL: All distinctive topic terms occur in the full document corpus, but no retrieved sentence was verified. Evidence: VPN access.
- **ticket priorities** — PARTIAL: All distinctive topic terms occur in the full document corpus, but no retrieved sentence was verified. Evidence: Tickets are classified P1 to P4.
- **software requests** — PARTIAL: All distinctive topic terms occur in the full document corpus, but no retrieved sentence was verified. Evidence: Software requests.
- **employment law disputes** — UNSUPPORTED: Terms 'disput', 'employment', 'law' do not occur in any document. Evidence: (none)
- **antivirus product recommendations** — UNSUPPORTED: Terms 'antivirus', 'product', 'recommendation' do not occur in any document. Evidence: (none)
- **helpdesk** — PARTIAL: All distinctive topic terms occur in the full document corpus, but no retrieved sentence was verified. Evidence: Helpdesk hours.
- **security** — SUPPORTED: A sufficiently relevant retrieved sentence states a concrete fact and matches the topic's key content words. Evidence: Personal software may not be installed without written approval from the security team.
