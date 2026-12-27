"""Put scripts/ on sys.path so the tests can import the PoC modules (they are scripts, not a package)."""
import sys
from pathlib import Path

POC_DIR = Path(__file__).resolve().parents[1]
SCRIPTS = POC_DIR / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
