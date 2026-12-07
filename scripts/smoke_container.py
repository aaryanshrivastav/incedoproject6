"""Smoke test for a running container or server (7.4, D-159).

Waits for ``/health/ready``, checks the web app and its Content-Security-Policy, signs in as a
guest, uploads a small HTML document, asks a question about it and checks the answer. Works
against any base URL; with fake providers (``FAKE_LLM_MODE=cite_first``) the answer must be a
cited, non-refused one. Exit status 0 only when every check passes.

    uv run python scripts/smoke_container.py --base-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import sys
import time

import httpx

DOCUMENT = (
    "<html><body><h1>Northwind Smoke Policy</h1>"
    "<p>The smoke test canary budget is 4217 dollars per quarter.</p></body></html>"
)
QUESTION = "What is the smoke test canary budget per quarter?"


def wait_ready(client: httpx.Client, timeout: float) -> float:
    """Poll ``/health/ready`` until 200; returns seconds waited. Raises TimeoutError."""
    started = time.monotonic()
    last = "no response"
    while time.monotonic() - started < timeout:
        try:
            resp = client.get("/health/ready")
            if resp.status_code == 200:
                return time.monotonic() - started
            last = f"{resp.status_code} {resp.text[:120]}"
        except httpx.HTTPError as exc:
            last = type(exc).__name__
        time.sleep(2.0)
    raise TimeoutError(f"/health/ready was not 200 after {timeout:.0f}s (last: {last})")


def run(base_url: str, *, ready_timeout: float, expect_citation: bool, web: bool) -> list[str]:
    """Run every check; returns the list of failures (empty when all pass)."""
    failures: list[str] = []

    def check(ok: bool, what: str) -> None:
        print(("PASS " if ok else "FAIL ") + what, flush=True)
        if not ok:
            failures.append(what)

    with httpx.Client(base_url=base_url, timeout=180.0) as client:
        waited = wait_ready(client, ready_timeout)
        check(True, f"/health/ready is 200 (after {waited:.0f}s)")
        check(client.get("/health").json() == {"status": "ok"}, "/health is ok")

        if web:
            page = client.get("/")
            csp = page.headers.get("content-security-policy", "")
            check(
                page.status_code == 200 and '<div id="root">' in page.text, "/ serves the web app"
            )
            check("default-src 'self'" in csp and "frame-ancestors 'none'" in csp, "web CSP is set")
            check(client.get("/chat").status_code == 200, "SPA fallback serves /chat")
            missing = client.get("/v1/no-such-route")
            check(
                missing.status_code == 404 and "error" in missing.json(),
                "unknown /v1 path keeps the JSON error envelope",
            )
            check(
                client.get("/..%2f.env").status_code in (400, 404),
                "path traversal to .env is refused",
            )

        guest = client.post("/v1/auth/guest")
        check(guest.status_code == 200, "guest sign-in works")
        if guest.status_code != 200:
            return failures
        headers = {"Authorization": f"Bearer {guest.json()['access_token']}"}
        hubs = client.get("/v1/hubs", headers=headers).json()
        check(bool(hubs), "the guest has a hub")
        if not hubs:
            return failures
        hub_id = hubs[0]["id"]

        up = client.post(
            f"/v1/hubs/{hub_id}/documents",
            headers=headers,
            files={"file": ("smoke-policy.html", DOCUMENT.encode(), "text/html")},
        )
        check(up.status_code in (200, 201) and up.json().get("chunks_created", 0) > 0,
              f"upload ingests the document (status {up.status_code})")  # fmt: skip

        ask = client.post(f"/v1/hubs/{hub_id}/query", headers=headers, json={"question": QUESTION})
        check(ask.status_code == 200, f"ask returns 200 (got {ask.status_code})")
        if ask.status_code == 200:
            body = ask.json()
            if expect_citation:
                check(not body["refusal"], "the answer is not a refusal")
                check(bool(body["citations"]), "the answer carries a citation")
            else:
                check("answer" in body and "refusal" in body, "the answer has the expected shape")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--ready-timeout", type=float, default=300.0)
    parser.add_argument(
        "--expect-citation",
        action="store_true",
        help="fake LLM in cite_first mode: require a citation",
    )
    parser.add_argument("--no-web", action="store_true", help="the app does not serve the web UI")
    args = parser.parse_args(argv)
    try:
        failures = run(
            args.base_url,
            ready_timeout=args.ready_timeout,
            expect_citation=args.expect_citation,
            web=not args.no_web,
        )
    except TimeoutError as exc:
        print(f"FAIL {exc}")
        return 1
    print(f"{len(failures)} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
