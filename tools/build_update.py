"""Build the small application ZIP for a GitHub Release. Run from a clean release checkout."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'BVM'))
from mha_reference import VERSION, updates


def build(folder):
    manifest = json.loads((ROOT/'tools/body_release.json').read_text(encoding='utf-8'))
    prefix = 'BVM/mha_reference/'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/('BVM-Update-'+VERSION+'.zip')
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w') as z:
        for name in sorted(manifest['source']):
            if name != 'BVM/OPEN_BVM.py' and not (
                    name.startswith(prefix) and updates.allowed(name[len(prefix):])):
                continue
            file = ROOT / name
            if file.resolve() != file:
                raise ValueError('Unexpected link ' + name)
            entry = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, file.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    data = stream.getvalue()
    item = dict(size=len(data), sha=hashlib.sha256(data).hexdigest(), version=VERSION)
    updates.verify(data,item)
    with path.open('xb') as release:
        release.write(data)
    print(path.name, item['sha'])
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    build(parser.parse_args().output)
