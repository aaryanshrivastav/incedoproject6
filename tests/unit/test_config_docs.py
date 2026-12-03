"""docs/CONFIGURATION.md must match the generator output and cover every setting."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_configuration_reference_is_up_to_date() -> None:
    """scripts/export_config_docs.py --check passes, so the reference cannot drift from Settings."""
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "export_config_docs.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_every_setting_is_documented() -> None:
    """Every Settings field appears in the generated reference table."""
    from kb.config import Settings

    text = (ROOT / "docs" / "CONFIGURATION.md").read_text(encoding="utf-8")
    for name in Settings.model_fields:
        assert f"| `{name}` |" in text, f"{name} is missing from docs/CONFIGURATION.md"
