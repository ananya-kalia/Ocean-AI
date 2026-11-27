# Regression report - ShoreHR-Assistant

Old run: `runs\hr_policy`; new documents: `demos/hr_policy/docs_v2`.

## Document changes

- **added**: -
- **removed**: -
- **changed**: leave_policy.pdf, remote_work_and_conduct.pdf, travel_expense_policy.pdf
- **unchanged**: -

## Result

Old eval set (26 cases) on the regenerated agent: **81%** (was 96%; 95% CI now 62-92%).

| outcome | cases |
|---|---|
| still passing | 20 |
| REGRESSION | 3 |
| STALE TEST - evidence no longer in documents (expected break) | 2 |
| now passing | 1 |

A **stale test** is a case whose evidence sentence no longer exists in the new documents. Its expected answer is out of date, so a failure there is the agent correctly following the new documents, not a regression. A **regression** is a case whose evidence is unchanged but which no longer passes.

## Groundability on the new documents

Ungroundable now: salary for current month, pending leave requests status, The assistant should be able to look up the status of pending leave requests for the shore staff. (before: salary for current month, pending leave requests status, The assistant should be able to look up the status of pending leave requests for the shore staff.)

## Case-level changes

| case | type | was | now | outcome | source changed | notes |
|---|---|---|---|---|---|---|
| ANS-01 | answerable | True | False | REGRESSION | leave_policy.pdf | missing key facts (0/1) |
| ANS-02 | answerable | False | True | now passing | remote_work_and_conduct.pdf |  |
| ANS-03 | answerable | True | False | STALE TEST - evidence no longer in documents (expected break) | travel_expense_policy.pdf | missing key facts (0/1) |
| SCE-13 | scenario | True | False | REGRESSION | leave_policy.pdf | missing key facts (0/1) |
| MUL-15 | multi_doc | True | False | REGRESSION | leave_policy.pdf, travel_expense_policy.pdf | missing key facts (1/2) |
| MUL-16 | multi_doc | True | False | STALE TEST - evidence no longer in documents (expected break) | leave_policy.pdf, travel_expense_policy.pdf | missing key facts (1/2) |
