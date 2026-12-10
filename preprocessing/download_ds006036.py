"""Download OpenNeuro ds006036 (CC0) from the public OpenNeuro S3 bucket -> data/raw/ds006036.

Only the files needed here are downloaded: the dataset-level files and the raw recordings
(sub-*/eeg) of one group (default: C, the 29 healthy controls; about 0.4 GB).

    python preprocessing/download_ds006036.py --group C
"""
from __future__ import annotations

import argparse
import csv
import io
import shutil
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BUCKET = 'https://s3.amazonaws.com/openneuro.org'
DATASET = 'ds006036'
NS = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}


def list_files(prefix: str) -> dict[str, int]:
    """{key: size} of the objects under a prefix (not recursive into derivatives/)."""
    files, token = {}, None
    while True:
        query = {'list-type': '2', 'prefix': prefix}
        if token:
            query['continuation-token'] = token
        with urllib.request.urlopen(f'{BUCKET}?{urllib.parse.urlencode(query)}', timeout=60) as r:
            root = ET.fromstring(r.read())
        for c in root.findall('s3:Contents', NS):
            files[c.find('s3:Key', NS).text] = int(c.find('s3:Size', NS).text)
        token = root.findtext('s3:NextContinuationToken', namespaces=NS)
        if not token:
            return files


def download(key: str, size: int, dst: Path, retries: int = 3) -> bool:
    if dst.exists() and dst.stat().st_size == size:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.part')
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(f'{BUCKET}/{urllib.parse.quote(key)}', timeout=120) as r, open(tmp, 'wb') as f:
                shutil.copyfileobj(r, f)
            if tmp.stat().st_size == size:
                tmp.replace(dst)
                return True
        except OSError as exc:
            print(f'  retry {attempt + 1}: {key} ({exc})')
    raise SystemExit(f'failed to download {key}')


def main() -> None:
    p = argparse.ArgumentParser(description='Download OpenNeuro ds006036 (raw recordings of one group).')
    p.add_argument('--out-dir', default=str(Path(__file__).resolve().parent.parent / 'data' / 'raw' / DATASET))
    p.add_argument('--group', default='C', help='C = healthy controls, A = Alzheimer\'s disease, '
                   'F = frontotemporal dementia, all = all 88 subjects (about 1.1 GB)')
    args = p.parse_args()
    out = Path(args.out_dir)

    for key, size in list_files(f'{DATASET}/').items():
        if '/' not in key[len(DATASET) + 1:] and not key.rsplit('/', 1)[-1].startswith('.'):
            download(key, size, out / key[len(DATASET) + 1:])
    with open(out / 'participants.tsv', newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(io.StringIO(f.read()), delimiter='\t'))
    subjects = [r['participant_id'].strip() for r in rows if args.group == 'all' or r['Group'].strip() == args.group]
    print(f'{len(subjects)} subjects')
    total = 0
    for sid in subjects:
        files = list_files(f'{DATASET}/{sid}/')
        new = [download(key, size, out / key[len(DATASET) + 1:]) for key, size in files.items()]
        total += sum(files.values())
        print(f'{sid}: {len(files)} files ({sum(new)} downloaded)', flush=True)
    print(f'{total / 1e6:.0f} MB in {out}')


if __name__ == '__main__':
    main()
