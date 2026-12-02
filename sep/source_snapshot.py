"""Keep exact project source alongside cloud experiment artifacts."""
import hashlib
import json
from pathlib import Path


def snapshot_sources(destination: str | Path, launcher_path: str | None = None) -> dict:
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    package = Path(__file__).parent
    sources = [(path, Path('sep') / path.name) for path in package.glob('*.py')]
    if launcher_path and Path(launcher_path).is_file():
        sources.append((Path(launcher_path), Path('launcher.py')))
    hashes = {}
    for source, relative in sources:
        content = source.read_bytes()
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        hashes[str(relative)] = hashlib.sha256(content).hexdigest()
    (destination / 'sha256.json').write_text(json.dumps(hashes, indent=2, sort_keys=True) + '\n')
    return hashes
