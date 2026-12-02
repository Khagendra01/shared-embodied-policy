"""Run Modal research from a small immutable local source snapshot."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    args = sys.argv[1:]
    launcher = 'scripts/research.py'
    if '--launcher' in args:
        position = args.index('--launcher')
        if position + 1 >= len(args):
            raise SystemExit('--launcher needs a script path')
        launcher = args[position + 1]
        if not launcher.startswith('scripts/') or '..' in Path(launcher).parts:
            raise SystemExit('Launcher must be a script in this repository')
        del args[position:position + 2]
    if '--output' not in args or args.index('--output') + 1 >= len(args):
        raise SystemExit('Pass the research job arguments and an explicit --output artifact path')
    root = Path(__file__).resolve().parents[1]
    index = args.index('--output') + 1
    if not Path(args[index]).is_absolute():
        args[index] = str(root / args[index])
    snapshot = Path(tempfile.mkdtemp(prefix='sep-research-source-'))
    for name in ('sep', 'scripts', 'configs'):
        shutil.copytree(root / name, snapshot / name,
                        ignore=shutil.ignore_patterns('__pycache__', '.pytest_cache'))
    print(f'Immutable Modal source snapshot: {snapshot}', flush=True)
    return subprocess.run(['modal', 'run', '--detach', launcher, *args],
                          cwd=snapshot).returncode


if __name__ == '__main__':
    raise SystemExit(main())
