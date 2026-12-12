"""Create a clean Vercel upload directory from the committed Streamlit source."""

import io
import subprocess
import tarfile
from pathlib import Path
from shutil import copy2, copytree
from tempfile import mkdtemp

from streamlit import __version__ as streamlit_version
from streamlit.file_util import get_static_dir

STREAMLIT_VERSION = "1.61.1"
PUBLIC_APP_PATHS = (
    ".streamlit/config.toml",
    "requirements.txt",
    "streamlit_*.py",
    "backend/app",
    "scripts/__init__.py",
    "scripts/bootstrap_data.py",
    "scripts/bootstrap_multiformat.py",
)


def main() -> None:
    if streamlit_version != STREAMLIT_VERSION:
        raise SystemExit(f"Use Streamlit {STREAMLIT_VERSION} to stage matching browser files.")

    root = Path(__file__).resolve().parents[1]
    source = subprocess.check_output(
        ["git", "archive", "HEAD", "--", *PUBLIC_APP_PATHS], cwd=root
    )
    stage = Path(mkdtemp(prefix="cricatlas-streamlit-preview-"))
    with tarfile.open(fileobj=io.BytesIO(source)) as archive:
        archive.extractall(stage, filter="data")

    for path in ("app.py", "vercel.json", "scripts/prepare_vercel_records.py"):
        copy2(root / path, stage / path)
    copytree(get_static_dir(), stage / "public")

    requirements = stage / "requirements.txt"
    lines = requirements.read_text().splitlines()
    lines = [f"streamlit=={STREAMLIT_VERSION}" if line.startswith("streamlit>=") else line for line in lines]
    requirements.write_text("\n".join(lines) + "\n")
    (stage / ".python-version").write_text("3.12\n")
    (stage / ".vercelignore").write_text(".env*\n.vercel\n")
    print(stage)


if __name__ == "__main__":
    main()
