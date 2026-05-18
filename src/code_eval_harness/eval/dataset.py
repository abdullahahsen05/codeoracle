from pathlib import Path
from pydantic import TypeAdapter
from code_eval_harness.agents.schemas import GoldenEntry


_adapter = TypeAdapter(list[GoldenEntry])


def load_dataset(path: str | Path) -> list[GoldenEntry]:
    path = Path(path)
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    import json
    entries = [json.loads(line) for line in lines]
    return _adapter.validate_python(entries)
