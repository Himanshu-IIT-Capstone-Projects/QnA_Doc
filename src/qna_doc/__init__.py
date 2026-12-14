__version__ = "0.1.0"
__description__ = "A package for question answering and document processing."


def main() -> int:
    """Run the Streamlit application through the uv console entry point."""
    import subprocess
    import sys
    from pathlib import Path

    app_path = Path(__file__).resolve().with_name("main.py")
    project_root = app_path.parents[2]
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path),
            "--server.port",
            "8921",
        ],
        cwd=project_root,
        check=False,
    )
    return completed.returncode