---
name: answer_retry_json
version: 1.0.0
purpose: Instruction appended to the answer prompt when the model's first reply was not valid JSON
variables: []
changelog: 1.0.0: Moved out of generation/generator.py unchanged (audit L1, D-066).
---

IMPORTANT: Your previous response was not valid JSON. You must output ONLY a valid JSON object matching the required schema.
