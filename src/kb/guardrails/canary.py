"""Per-process canary token for prompt-leak detection (D-094).

The token is random, lives only in memory and is generated the first time it is needed in a
process. Prompts carry it through the ``{{canary}}`` slot. It is never logged, stored or
returned: an answer that contains it has leaked the instructions and is blocked.
"""

import re
import secrets
from functools import cache

CANARY_SLOT = "{{canary}}"
_NON_ALNUM = re.compile(r"[^0-9a-z]+")


@cache
def get_canary() -> str:
    """The canary for this process, for example ``kbcanary-3f9c...``. Never log this value."""
    return f"kbcanary-{secrets.token_hex(8)}"


def render_canary(prompt_text: str) -> str:
    """Fill the ``{{canary}}`` slot of a prompt with this process's canary."""
    if CANARY_SLOT not in prompt_text:
        return prompt_text
    return prompt_text.replace(CANARY_SLOT, get_canary())


def contains_canary(text: str) -> bool:
    """True if ``text`` holds the canary, ignoring case and any separators or spacing."""
    squashed = _NON_ALNUM.sub("", text.casefold())
    return _NON_ALNUM.sub("", get_canary()) in squashed
