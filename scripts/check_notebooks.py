"""Check and execute the two output-free, pure-Python demonstration notebooks."""
from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    for path in sorted((root / "notebooks").glob("*.ipynb")):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        namespace = {"__name__": "__notebook_smoke__"}
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            if cell.get("outputs") or cell.get("execution_count") is not None:
                raise ValueError(f"{path.name}, cell {index}: stored output is not allowed")
            source = "".join(cell["source"])
            exec(compile(source, f"{path.name}:cell{index}", "exec"), namespace)
        print(f"Checked: {path.name}")


if __name__ == "__main__":
    main()
