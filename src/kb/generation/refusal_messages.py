"""The fixed text of every refusal the answer generator writes (audit phase 5 round 4, F1; D-125).

A refusal never carries text the model wrote: the model's own ``answer`` field on a refusal is
untrusted (a poisoned document can make it say anything), and nothing downstream screened it.
The generator uses these messages, the output guard accepts only these on a refusal, and history
built from stored refusals replays ``MODEL_DECLINED_MESSAGE`` instead of the stored text.
"""

INVALID_OUTPUT_MESSAGE = "Failed to generate a valid structured response."
UNCITED_MESSAGE = "Refused: insufficient citation grounding in reference documents."
MODEL_DECLINED_MESSAGE = "I couldn't find an answer to that in your documents."

GENERATOR_REFUSAL_MESSAGES = frozenset(
    {INVALID_OUTPUT_MESSAGE, UNCITED_MESSAGE, MODEL_DECLINED_MESSAGE}
)
