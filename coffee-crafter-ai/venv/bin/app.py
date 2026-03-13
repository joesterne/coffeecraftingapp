from pathlib import Path
import runpy


project_app = Path(__file__).resolve().parents[2] / "app.py"

if not project_app.exists():
    raise FileNotFoundError(f"Expected project app at {project_app}")

runpy.run_path(str(project_app), run_name="__main__")
