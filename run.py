"""Start the app:  python run.py   (works from any folder; always uses this project's light theme)."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)  # so .streamlit/config.toml is always found
os.environ.setdefault("STREAMLIT_THEME_BASE", "light")

from streamlit.web import cli  # noqa: E402

if __name__ == "__main__":
    sys.argv = ["streamlit", "run", str(ROOT / "app.py"), *sys.argv[1:]]
    sys.exit(cli.main())
