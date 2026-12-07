---
name: judge_retry_json
version: 1.0.0
purpose: Instruction appended to a judge prompt when the judge model's first reply was not valid JSON
variables: []
changelog: 1.0.0: Moved out of evaluation/metrics/judge.py unchanged (audit L1, D-066).
---

IMPORTANT: Your previous output was not valid JSON. Output ONLY a valid JSON object matching the schema.
