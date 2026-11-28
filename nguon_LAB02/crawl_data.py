from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError
import csv
import hashlib
import io
import json
import re
import time
import numpy as np
from PIL import Image
REPO = 'niklashenning/hwd-1000-dataset'
COMMIT = '93b3ba9e45624ee557360229a42298eaa6b3a106'
BASE = f'https://raw.githubusercontent.com/{REPO}/{COMMIT}/'

def download(url):
    for attempt in range(3):
        try:
            request = Request(url, headers={'User-Agent': 'DS012-LAB02-educational-collector'})
            with urlopen(request, timeout=30) as response:
                return response.read()
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)

def image_pixels(path):
    with Image.open(path) as source:
        rgba = source.convert('RGBA')
        if rgba.size != (28, 28):
            raise ValueError(f'Invalid size: {path}')
        background = Image.new('RGBA', rgba.size, 'white')
        pixels = np.asarray(Image.alpha_composite(background, rgba).convert('L'))
    if pixels.min() == pixels.max():
        raise ValueError(f'Empty image: {path}')
    return pixels

def crawl(output_dir='data/web_digits'):
    folder = Path(output_dir)
    (folder / 'images').mkdir(parents=True, exist_ok=True)
    catalog = download(BASE + 'dataset.csv')
    (folder / 'upstream_dataset.csv').write_bytes(catalog)
    for upstream, local in [('LICENSE', 'LICENSE_UPSTREAM.txt'), ('README.md', 'README_UPSTREAM.md')]:
        (folder / local).write_bytes(download(BASE + upstream))
    entries = list(csv.DictReader(io.StringIO(catalog.decode('utf-8-sig'))))
    if len(entries) != 1000:
        raise ValueError('Expected 1000 images')
    for entry in entries:
        match = re.fullmatch('img/([0-9])-([0-9]{3})\\.png', entry['image'])
        if not match or int(match.group(1)) != int(entry['label']):
            raise ValueError(f'Invalid label: {entry}')

    def fetch(entry):
        url = BASE + entry['image']
        target = folder / 'images' / Path(entry['image']).name
        cached = target.exists()
        raw = target.read_bytes() if cached else download(url)
        pixels = image_pixels(io.BytesIO(raw))
        if not cached:
            target.write_bytes(raw)
            time.sleep(0.1)
        return {
            'image': 'images/' + target.name,
            'label': int(entry['label']),
            'source_url': url,
            'sha256_file': hashlib.sha256(raw).hexdigest(),
            'sha256_pixels': hashlib.sha256(pixels.tobytes()).hexdigest(),
        }
    kept, duplicates, seen = ([], [], {})
    with ThreadPoolExecutor(max_workers=4) as workers:
        for number, row in enumerate(workers.map(fetch, entries), 1):
            digest = row['sha256_pixels']
            if digest in seen:
                previous = seen[digest]
                if row['label'] != previous['label']:
                    raise ValueError('Conflicting labels')
                duplicates.append({'image': row['image'], 'same_as': previous['image']})
            else:
                seen[digest] = row
                kept.append(row)
            if number % 100 == 0:
                print(f'Images: {number}/{len(entries)}', flush=True)
    columns = ['image', 'label', 'source_url', 'sha256_file', 'sha256_pixels']
    with (folder / 'manifest.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(kept)
    counts = {str(label): sum((r['label'] == label for r in kept)) for label in range(10)}
    report = {
        'repository': 'https://github.com/' + REPO,
        'source_commit': COMMIT,
        'collected_at_utc': datetime.now(timezone.utc).isoformat(),
        'catalog_sha256': hashlib.sha256(catalog).hexdigest(),
        'source_images': len(entries),
        'unique_images': len(kept),
        'per_class': counts,
        'duplicates_removed': duplicates,
        'label_origin': 'dataset.csv',
    }
    (folder / 'collection_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Counts:', counts)
    return report


if __name__ == '__main__':
    crawl()
