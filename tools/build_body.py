"""Build a Windows kit from this checkout plus the pinned release resources.

Usage: python tools/build_body.py previous/BVM-Body-Windows.zip dist
A local staging folder can be supplied in place of the previous release.
Only files enumerated in body_release.json are ever copied.
"""
import argparse
import ast
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / 'tools' / 'body_release.json'
NAME = 'BVM-Body-Windows.zip'
STATIC = ('Workbench/', 'Model_Licenses/', 'Examples/Track/', 'BVM/research/conic_runtime/')
GUIDES = ('BVM-Quick-Guide-EN.mp4', 'BVM-Quick-Guide-RU.mp4')
APP = ('BVM/', 'docs/', 'Examples/')
EXTRA = {'INSTALL_BVM.py', 'NOTICES.md', 'START_HERE.html', 'tools/BVM_CHECK.py'}


def validate(spec):
    names = set()
    for external, items in [(False, spec['source']), (True, spec['resources'])]:
        for name in items:
            path = PurePosixPath(name)
            if (path.as_posix() != name or path.is_absolute() or not path.parts
                    or any(x in name for x in (':', '\\', '\x00', '__pycache__'))
                    or any(p.startswith('.') or p.endswith((' ', '.')) for p in path.parts)
                    or name.casefold() in names):
                raise ValueError('Invalid or duplicate release entry ' + repr(name))
            resource = name.startswith(STATIC) or name in GUIDES
            if resource != external or (not resource and not (
                    name.startswith(APP) or name in EXTRA)):
                raise ValueError('Unexpected file in release manifest ' + name)
            names.add(name.casefold())
    return sorted([*spec['source'], *spec['resources']])


def read(folder, name):
    path = folder / name
    # Reject symlinks and junctions even if the directory belongs to a developer.
    if path.resolve() != path or not path.is_file():
        raise ValueError('Expected a plain file ' + name)
    return path.read_bytes()


def build(resources, output, *, root=ROOT, manifest=SPEC):
    spec = json.loads(manifest.read_text(encoding='utf-8'))
    names = validate(spec)
    root, resources, output = (p.resolve() for p in (root, resources, output))
    output.mkdir(parents=True, exist_ok=True)
    final = output / NAME
    if final.exists():
        raise FileExistsError(final)
    folder = resources.is_dir()
    with TemporaryDirectory(dir=output) as scratch:
        temp = Path(scratch) / NAME
        with (nullcontext() if folder else ZipFile(resources)) as base, ZipFile(temp, 'x') as out:
            for name in names:
                if name in spec['resources']:
                    data = read(resources, name) if folder else base.read(name)
                    if sha256(data).hexdigest() != spec['resources'][name]:
                        raise ValueError('Wrong release resource ' + name)
                else:
                    data = read(root, name)
                if name.endswith('.py'):
                    ast.parse(data, filename=name, feature_version=(3, 9))
                item = ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
                item.create_system = 3
                item.external_attr = 0o100644 << 16
                out.writestr(item, data, compress_type=ZIP_DEFLATED, compresslevel=6)
        with ZipFile(temp) as built:
            if built.namelist() != names or built.testzip() is not None:
                raise ValueError('Invalid Windows ZIP')
        if final.exists():
            raise FileExistsError(final)
        temp.rename(final)
    return final


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('resources', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = build(args.resources, args.output)
    print(result.name, result.stat().st_size, sha256(result.read_bytes()).hexdigest())
