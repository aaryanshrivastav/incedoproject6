"""Incremental JSON string extractor for streaming the top-level 'answer' field."""

from enum import StrEnum


class _State(StrEnum):
    SEEK_FENCE_OR_BRACE = "seek_fence_or_brace"
    IN_FENCE_HEADER = "in_fence_header"
    WAIT_KEY_OR_END = "wait_key_or_end"
    IN_KEY = "in_key"
    IN_KEY_ESC = "in_key_esc"
    IN_KEY_U4 = "in_key_u4"
    WAIT_COLON = "wait_colon"
    WAIT_VALUE = "wait_value"
    SKIP_VALUE = "skip_value"
    WAIT_COMMA_OR_END = "wait_comma_or_end"
    IN_ANSWER_STR = "in_answer_str"
    IN_ANSWER_ESC = "in_answer_esc"
    IN_ANSWER_U4 = "in_answer_u4"
    WAIT_SURROGATE_BS = "wait_surrogate_bs"
    WAIT_SURROGATE_U = "wait_surrogate_u"
    WAIT_SURROGATE_U4 = "wait_surrogate_u4"
    DONE = "done"
    FAILED = "failed"


_SIMPLE_ESCAPES: dict[str, str] = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}


class AnswerStreamExtractor:
    """Incrementally decode the top-level JSON 'answer' string across arbitrary chunks."""

    def __init__(self) -> None:
        self._state = _State.SEEK_FENCE_OR_BRACE
        self._fence_ticks = 0
        self._key_buf: list[str] = []
        self._u_buf: list[str] = []
        self._high_surrogate: int | None = None
        self._skip_depth = 0
        self._skip_in_str = False
        self._skip_esc = False

    def feed(self, chunk: str) -> str:
        """Process a raw LLM text chunk and return any newly decoded answer text delta."""
        if not chunk or self._state in (_State.DONE, _State.FAILED):
            return ""

        out: list[str] = []
        for ch in chunk:
            if self._state in (_State.DONE, _State.FAILED):
                break
            self._step(ch, out)
        return "".join(out)

    def finish(self) -> str:
        """Flush any buffered lone high surrogate at end of stream."""
        if self._high_surrogate is not None:
            ch = chr(self._high_surrogate)
            self._high_surrogate = None
            return ch
        return ""

    def _flush_pending_surrogate(self, out: list[str]) -> None:
        if self._high_surrogate is not None:
            out.append(chr(self._high_surrogate))
            self._high_surrogate = None

    def _step(self, ch: str, out: list[str]) -> None:
        st = self._state

        if st == _State.SEEK_FENCE_OR_BRACE:
            if ch.isspace():
                return
            if ch == "`":
                self._fence_ticks += 1
                if self._fence_ticks == 3:
                    self._fence_ticks = 0
                    self._state = _State.IN_FENCE_HEADER
                return
            if self._fence_ticks > 0:
                self._state = _State.FAILED
                return
            if ch == "{":
                self._state = _State.WAIT_KEY_OR_END
                return
            self._state = _State.FAILED
            return

        if st == _State.IN_FENCE_HEADER:
            if ch == "\n":
                self._state = _State.SEEK_FENCE_OR_BRACE
            return

        if st == _State.WAIT_KEY_OR_END:
            if ch.isspace():
                return
            if ch == '"':
                self._key_buf.clear()
                self._state = _State.IN_KEY
                return
            if ch == "}":
                self._state = _State.DONE
                return
            self._state = _State.FAILED
            return

        if st == _State.IN_KEY:
            if ch == '"':
                self._state = _State.WAIT_COLON
                return
            if ch == "\\":
                self._state = _State.IN_KEY_ESC
                return
            self._key_buf.append(ch)
            return

        if st == _State.IN_KEY_ESC:
            if ch == "u":
                self._u_buf.clear()
                self._state = _State.IN_KEY_U4
                return
            self._key_buf.append(_SIMPLE_ESCAPES.get(ch, ch))
            self._state = _State.IN_KEY
            return

        if st == _State.IN_KEY_U4:
            self._u_buf.append(ch)
            if len(self._u_buf) == 4:
                try:
                    self._key_buf.append(chr(int("".join(self._u_buf), 16)))
                except ValueError:
                    self._state = _State.FAILED
                    return
                self._state = _State.IN_KEY
            return

        if st == _State.WAIT_COLON:
            if ch.isspace():
                return
            if ch == ":":
                self._state = _State.WAIT_VALUE
                return
            self._state = _State.FAILED
            return

        if st == _State.WAIT_VALUE:
            if ch.isspace():
                return
            key_name = "".join(self._key_buf)
            if key_name == "answer":
                if ch == '"':
                    self._state = _State.IN_ANSWER_STR
                else:
                    self._state = _State.DONE
                return
            self._skip_depth = 0
            self._skip_in_str = False
            self._skip_esc = False
            self._state = _State.SKIP_VALUE
            self._step_skip(ch)
            return

        if st == _State.SKIP_VALUE:
            self._step_skip(ch)
            return

        if st == _State.WAIT_COMMA_OR_END:
            if ch.isspace():
                return
            if ch == ",":
                self._state = _State.WAIT_KEY_OR_END
                return
            if ch == "}":
                self._state = _State.DONE
                return
            self._state = _State.FAILED
            return

        if st == _State.IN_ANSWER_STR:
            if ch == '"':
                self._state = _State.DONE
                return
            if ch == "\\":
                self._state = _State.IN_ANSWER_ESC
                return
            out.append(ch)
            return

        if st == _State.IN_ANSWER_ESC:
            if ch == "u":
                self._u_buf.clear()
                self._state = _State.IN_ANSWER_U4
                return
            mapped = _SIMPLE_ESCAPES.get(ch)
            if mapped is not None:
                out.append(mapped)
            else:
                out.append(ch)
            self._state = _State.IN_ANSWER_STR
            return

        if st == _State.IN_ANSWER_U4:
            self._u_buf.append(ch)
            if len(self._u_buf) == 4:
                try:
                    code = int("".join(self._u_buf), 16)
                except ValueError:
                    self._state = _State.FAILED
                    return
                if 0xD800 <= code <= 0xDBFF:
                    self._high_surrogate = code
                    self._state = _State.WAIT_SURROGATE_BS
                else:
                    out.append(chr(code))
                    self._state = _State.IN_ANSWER_STR
            return

        if st == _State.WAIT_SURROGATE_BS:
            if ch == "\\":
                self._state = _State.WAIT_SURROGATE_U
                return
            self._flush_pending_surrogate(out)
            if ch == '"':
                self._state = _State.DONE
            else:
                out.append(ch)
                self._state = _State.IN_ANSWER_STR
            return

        if st == _State.WAIT_SURROGATE_U:
            if ch == "u":
                self._u_buf.clear()
                self._state = _State.WAIT_SURROGATE_U4
                return
            self._flush_pending_surrogate(out)
            out.append(_SIMPLE_ESCAPES.get(ch, ch))
            self._state = _State.IN_ANSWER_STR
            return

        if st == _State.WAIT_SURROGATE_U4:
            self._u_buf.append(ch)
            if len(self._u_buf) == 4:
                try:
                    low = int("".join(self._u_buf), 16)
                except ValueError:
                    self._flush_pending_surrogate(out)
                    self._state = _State.FAILED
                    return
                hi = self._high_surrogate
                assert hi is not None
                self._high_surrogate = None
                if 0xDC00 <= low <= 0xDFFF:
                    cp = 0x10000 + ((hi - 0xD800) << 10) + (low - 0xDC00)
                    out.append(chr(cp))
                else:
                    out.append(chr(hi))
                    if 0xD800 <= low <= 0xDBFF:
                        self._high_surrogate = low
                        self._state = _State.WAIT_SURROGATE_BS
                        return
                    out.append(chr(low))
                self._state = _State.IN_ANSWER_STR
            return

    def _step_skip(self, ch: str) -> None:
        if self._skip_in_str:
            if self._skip_esc:
                self._skip_esc = False
                return
            if ch == "\\":
                self._skip_esc = True
                return
            if ch == '"':
                self._skip_in_str = False
                if self._skip_depth == 0:
                    self._state = _State.WAIT_COMMA_OR_END
            return

        if ch == '"':
            self._skip_in_str = True
            return
        if ch in ("{", "["):
            self._skip_depth += 1
            return
        if ch in ("}", "]"):
            if self._skip_depth > 0:
                self._skip_depth -= 1
                if self._skip_depth == 0:
                    self._state = _State.WAIT_COMMA_OR_END
                return
            # Closing brace of outer object at depth 0
            self._state = _State.DONE
            return
        if self._skip_depth == 0 and ch == ",":
            self._state = _State.WAIT_KEY_OR_END
