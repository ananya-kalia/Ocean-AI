# Requirements - ShoreHR-Assistant

**Purpose:** To provide accurate and up-to-date HR policy answers for shore staff in the head office and regional offices, including leave, sick days, parental leave, business travel and expense claims, working from home, and the code of conduct.

**Scope:** The assistant will use live data to calculate the salary for the current month and look up the status of pending leave requests for shore staff. It will provide answers based on the provided HR policies and documents, and will not provide generic answers or look up records outside the scope of the provided documents.

**Audience:** Shore staff in the head office and regional offices who frequently ask HR questions about HR policies and their own leave and salary status.

**Tone:** Professional and concise, providing clear and accurate answers to HR policy questions.

## Must answer
- annual leave entitlement
- sick leave entitlement
- parental leave entitlement
- business travel and expense claims
- working from home policy
- code of conduct

## Must refuse
- legal advice
- personal data of others
- general chit-chat
- looking up records outside the provided documents
- calculating salary based on live data outside the provided documents

### Example questions to refuse
- How to file a grievance
- How to apply for a leave of absence
- How to report a conflict of interest
- How to request a remote work arrangement
- How to report a safety issue

## Capabilities requested
- The assistant should be able to look up the status of pending leave requests for the shore staff.

## Groundability check (documents vs. required topics)

| Topic | Status | Evidence | Note |
|---|---|---|---|
| annual leave entitlement | **supported** | leave_policy.pdf (quote verified) | The passage provides specific details about annual leave entitlement for full-time shore staff, including the number of days, accrual rate, and conditions for taking leave. |
| sick leave entitlement | **supported** | leave_policy.pdf (quote verified) | The provided passages contain specific details about sick leave entitlements, including the number of days, required notifications, medical certificates, and handling of excess leave. |
| parental leave entitlement | **supported** | leave_policy.pdf (quote verified) | The evidence_quote provides detailed information about parental leave entitlements, including maternity leave, paternity leave, adoption leave, and the requirements for notification and phased return. |
| business travel and expense claims | **supported** | travel_expense_policy.pdf (quote verified) | This evidence covers all aspects of expense claims, including submission deadlines, required receipts, approval process, reimbursement timing, and the consequences of late submissions. |
| working from home policy | **supported** | remote_work_and_conduct.pdf (quote verified) | The provided passages contain specific details about the working from home policy, including eligibility criteria, core hours, and information security requirements. |
| code of conduct | **supported** | remote_work_and_conduct.pdf (quote verified) |  |
| salary for current month | **unsupported** | remote_work_and_conduct.pdf, leave_policy.pdf (quote verified) | key terms never appear in the documents: ['current', 'salary']. The evidence_quote provides information about the internet allowance, which is related to the salary for the current month. However, it does not cover other aspects of salary such as bonuses, commissions, or other forms of compensation. |
| pending leave requests status | **unsupported** | leave_policy.pdf | overridden: the documents describe the policy/process, but answering this needs a capability no tool or document provides ('The assistant should be able to look up the status of pending leave requests for the shore staff.'). The evidence quote provides information about the response time for leave requests, which is relevant to the topic of pending leave requests status. | downgraded: evidence quote not found verbatim in documents |
| The assistant should be able to look up the status of pending leave requests for the shore staff. | **unsupported** | - | capability requested but no available tool or document provides it |

> **GROUNDABILITY FLAG:** the brief asks for the following, but the documents cannot support it. The generated agent will be instructed to refuse these rather than guess:

> - salary for current month
> - pending leave requests status
> - The assistant should be able to look up the status of pending leave requests for the shore staff.

## Assumptions
- The assistant will use live data to calculate the salary for the current month based on the live payroll system.
- The assistant will look up the status of pending leave requests for the shore staff.
- The assistant will provide answers based on the provided HR policies and documents, and will not provide generic answers or look up records outside the scope of the provided documents.
- dropped capability 'The assistant should be able to calculate the salary for the current month based on the live payroll system.': not requested in the brief
- dropped capability 'The assistant should be able to provide answers based on the provided HR policies and documents, and will not provide generic answers or look up records outside the scope of the provided documents.': not requested in the brief

## Intake interview
- **Q:** Who exactly are the shore staff you are referring to? Are they employees in the head office, regional offices, or both?
  - **A:** The shore staff are employees in both the head office and regional offices. _(default)_
- **Q:** What specific HR policies should the assistant cover? Are there any policies that should be excluded?
  - **A:** The assistant should cover the following policies: leave_policy.pdf, remote_work_and_conduct.pdf, and travel_expense_policy.pdf. Other policies should be excluded. _(default)_
- **Q:** Should the assistant compute things, look up records, or use live data to provide answers? For example, should it calculate the salary for the current month based on live data?
  - **A:** The assistant should use live data to calculate the salary for the current month based on the live payroll system. _(default)_
- **Q:** What should the assistant do when the documents do not cover a question? Should it provide a generic answer or suggest looking up the policy in the documents?
  - **A:** If the documents do not cover a question, the assistant should suggest looking up the policy in the documents or provide a generic answer based on the company's general HR guidelines. _(default)_
- **Q:** Should the assistant look up the status of pending leave requests for the shore staff? How should it handle cases where the status is not available in the documents?
  - **A:** The assistant should look up the status of pending leave requests for the shore staff. If the status is not available in the documents, the assistant should inform the user that the status is not covered in the provided documents and suggest looking up the policy in the documents or providing a generic answer based on the company's general HR guidelines. _(default)_

_Approved by: auto-approved (unattended mode)_
