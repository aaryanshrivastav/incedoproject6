---
name: answer_retry_uncited
version: 1.0.0
purpose: Instruction appended to the answer prompt when the model's answer carried no valid citation
variables: []
changelog: 1.0.0: Moved out of generation/generator.py unchanged (audit L1, D-066).
---

CRITICAL: Previous answer contained zero valid citations from <context>.
Every claim must cite a source label such as [[chunk:S1]]. If context lacks evidence, declare a refusal.
