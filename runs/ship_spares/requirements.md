# Requirements - ShipSparesAssistant

**Purpose:** Speed up ship-spares procurement for fleet technical superintendents

**Scope:** The assistant will look up parts in the spares catalogue, calculate order totals, explain the terms of preferred suppliers, and internal procurement approval rules.

**Audience:** Fleet technical superintendents who are engineers and have a basic understanding of procurement processes and technical specifications

**Tone:** Professional and precise, avoiding unnecessary fluff and using technical terms when necessary

## Must answer
- part number lookup
- price lookup
- stock level
- lead time
- compatible engine
- supplier
- total order cost
- preferred supplier terms
- approval thresholds
- emergency purchase criteria

## Must refuse
- detailed explanations of all parts
- real-time live data updates
- complex financial calculations not covered in the provided documents

### Example questions to refuse
- Detailed explanations of all parts
- Real-time live data updates
- Complex financial calculations not covered in the provided documents

## Groundability check (documents vs. required topics)

| Topic | Status | Evidence | Note |
|---|---|---|---|
| part number lookup | **supported** |  (quote verified) | The evidence_quote provides a concrete example of a part number (PMP-4208) and its associated details, which can be used to answer typical questions on the topic of 'part number lookup'. | answerable with tool(s): csv_lookup |
| price lookup | **supported** | spares_catalogue.csv, spares_catalogue.csv, spares_catalogue.csv, spares_catalogue.csv (quote verified) | The evidence_quote provides a unit price and other relevant details for a part, which is directly relevant to the 'price lookup' topic. | answerable with tool(s): csv_lookup |
| stock level | **supported** |  (quote verified) | The evidence_quote provides information about the stock quantity (3) and criticality (yes) for the PMP-4208 part. | answerable with tool(s): csv_lookup |
| lead time | **partial** | procurement_policy.pdf, supplier_terms_poseidon.pdf, spares_catalogue.csv | The evidence_quote is taken from the 'procurement_policy.pdf' document. The other documents 'supplier_terms_poseidon.pdf' and 'spares_catalogue.csv' touch on lead time but do not provide concrete information about it. | downgraded: evidence quote not found verbatim in documents | answerable with tool(s): current_date |
| compatible engine | **supported** |  (quote verified) | The passages provide information about engines compatible with parts, but do not cover all aspects of the topic such as a comprehensive list of compatible engines or detailed information about each engine. |
| supplier | **supported** | procurement_policy.pdf, supplier_terms_poseidon.pdf, supplier_terms_aegean.pdf (quote verified) | The evidence_quote provides information about the preferred suppliers for main engine and auxiliary engine spares, which is relevant to the topic of suppliers. |
| total order cost | **supported** | procurement_policy.pdf, supplier_terms_aegean.pdf, supplier_terms_poseidon.pdf, supplier_terms_aegean.pdf, supplier_terms_aegean.pdf (quote verified) | The evidence_quote comes from multiple documents, but it covers the total order cost approval thresholds and related costs such as shipping and surcharges, which are crucial for answering typical questions on this topic. | answerable with tool(s): calculator |
| preferred supplier terms | **supported** | procurement_policy.pdf, supplier_terms_poseidon.pdf, supplier_terms_aegean.pdf, supplier_terms_poseidon.pdf (quote verified) | The evidence_quote provides the names of the preferred suppliers and their areas of supply, which is crucial information for answering typical questions about the topic. |
| approval thresholds | **supported** | procurement_policy.pdf (quote verified) | The evidence_quote provides detailed information about the approval thresholds, including specific order value ranges and approvers for different order values. |
| emergency purchase criteria | **supported** | procurement_policy.pdf (quote verified) |  |

## Assumptions
- The assistant will use live data for real-time updates if available, and provide default answers when the documents do not cover a question.
- dropped capability 'The assistant should compute things, look up records, and use live data as specified in the brief.': not requested in the brief

## Intake interview
- **Q:** Who exactly are the users of this AI assistant and what do they already know?
  - **A:** The users are fleet technical superintendents who are engineers and have a basic understanding of procurement processes and technical specifications. _(default)_
- **Q:** Which topics must be covered and which must be refused in the assistant's functionality?
  - **A:** The topics that must be covered are: looking up parts in the spares catalogue, calculating order totals, explaining the terms of preferred suppliers, and internal procurement approval rules. The topics that must be refused are: detailed explanations of all parts, real-time live data updates, and complex financial calculations not covered in the provided documents. _(default)_
- **Q:** What is the tone, length, and language of the assistant's answers?
  - **A:** The tone should be professional and precise. The answers should be concise and to the point, avoiding unnecessary fluff. The language should be clear and use technical terms when necessary. _(default)_
- **Q:** Should the assistant compute things, look up records, or use live data?
  - **A:** The assistant should look up records from the provided documents (procurement_policy.pdf, spares_catalogue.csv, supplier_terms_aegean.pdf, supplier_terms_poseidon.pdf) and use live data for real-time updates if available. _(default)_
- **Q:** What should the assistant do when the documents do not cover a question?
  - **A:** When the documents do not cover a question, the assistant should provide a default answer based on the available information and the safest, most conservative reasonable default consistent with the brief. _(default)_

_Approved by: auto-approved (unattended mode)_
