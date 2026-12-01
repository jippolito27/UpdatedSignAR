"""Fetch labeled ASL Citizen clips for the current vocabulary and train.

Uses official participant splits and HTTP ranges, not a whole archive download.
Data is for non-commercial research under Microsoft's dataset license.
"""
import argparse
import csv
from io import StringIO
import json
from pathlib import Path
import uuid
import zlib

import numpy as np
from active_learning import ROOT, STORE, BASE, active_path, atomic_json, clip_features, digest, load_model, trim_recording

URL = 'https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip'
LICENSE = 'https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/'


def select_rows(tables, labels, limit):
    """Keep official labels/splits; round-robin signers for broader coverage."""
    participants = {split: {r['Participant ID'] for r in rows} for split, rows in tables.items()}
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        if participants.get(a, set()) & participants.get(b, set()):
            raise ValueError('Official participant splits overlap')
    selected = []
    seen = set()
    for split, rows in tables.items():
        for label in labels:
            groups = {}
            for row in rows:
                if row['Gloss'].strip() == label:
                    groups.setdefault(row['Participant ID'], []).append(row)
            count = 0
            while groups and count < limit:
                for signer in sorted(list(groups)):
                    row = groups[signer].pop(0)
                    if not groups[signer]:
                        del groups[signer]
                    video = row['Video file']
                    if video in seen:
                        raise ValueError(f'Duplicate video in source splits: {video}')
                    seen.add(video)
                    selected.append(dict(row, split=split))
                    count += 1
                    if count == limit:
                        break
    return selected


def save_features(video, output, label, split, participant, cp):
    from extract_landmarks import extract_video
    if output.exists():
        with np.load(output, allow_pickle=False) as saved:
            if str(saved['gloss'].item()) != label or str(saved['split'].item()) != split:
                raise ValueError('Existing feature metadata conflicts with dataset')
        return 'cached'
    arrays = trim_recording(extract_video(video))
    if arrays['hand_present'].any(axis=1).mean() < .5:
        raise ValueError('Insufficient signer-associated hand tracking')
    clip_features(arrays, label, cp['preprocessing'])
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.tmp')
    with temporary.open('wb') as f:
        np.savez_compressed(f, **arrays, gloss=label, split=split,
                            participant=participant, video_file=video.name,
                            source_url=URL, source_sha256=digest(video),
                            tracker_version='signer_lock_v1')
    temporary.replace(output)
    return 'saved'


def retry_report(report, features=ROOT / 'features'):
    """Retry failed extraction from already downloaded files without network access."""
    _, cp = load_model(active_path())
    previous = json.loads(report.read_text())
    results = []
    for row in previous['items']:
        if row['status'] != 'failed':
            continue
        item = dict(row)
        try:
            name, split, label = row['video'], row['split'], row['label']
            if Path(name).name != name or split not in ('train', 'val', 'test') or label not in cp['labels']:
                raise ValueError('Invalid report metadata')
            video = report.parent / 'videos' / name
            output = Path(features) / split / (Path(name).stem + '.npz')
            item['status'] = save_features(video, output, label, split, row['participant'], cp)
            item.pop('error', None)
            item.update(path=str(output), video_sha256=digest(video))
        except Exception as error:
            item.update(status='failed', error=str(error))
        results.append(item)
        print(f"Retry {row['split']}/{row['label']}: {item['status']} {item.get('error', '')}", flush=True)
    atomic_json(report.with_name('retry-' + uuid.uuid4().hex + '.json'),
                {'source': URL, 'license': LICENSE, 'items': results})
    return results


def download(limit=10, splits=('train', 'val'), features=ROOT / 'features', data=ROOT / 'data' / 'ASL_Citizen'):
    from remotezip import RemoteZip
    from extract_landmarks import extract_video
    _, cp = load_model(active_path())
    data, features = Path(data), Path(features)
    data.mkdir(parents=True, exist_ok=True)
    results = []
    report = data / f'download-{uuid.uuid4().hex}.json'
    with RemoteZip(URL, timeout=60) as archive:
        names = set(archive.namelist())
        tables = {}
        for split in ('train', 'val', 'test'):
            name = next(n for n in names if n.endswith(f'/splits/{split}.csv'))
            tables[split] = list(csv.DictReader(StringIO(archive.read(name).decode('utf-8-sig'))))
        rows = select_rows(tables, cp['labels'], limit)
        rows = [r for r in rows if r['split'] in splits]
        for i, row in enumerate(rows, 1):
            filename, split, label = row['Video file'], row['split'], row['Gloss'].strip()
            item = {'video': filename, 'split': split, 'label': label, 'participant': row['Participant ID']}
            try:
                if Path(filename).name != filename:
                    raise ValueError('Unsafe dataset filename')
                source = next(n for n in names if n.endswith('/videos/' + filename))
                info = archive.getinfo(source)
                if info.file_size > 128 * 1024 * 1024:
                    raise ValueError('Clip exceeds 128 MiB download limit')
                video = data / 'videos' / filename
                video.parent.mkdir(parents=True, exist_ok=True)
                if not video.exists() or video.stat().st_size != info.file_size or zlib.crc32(video.read_bytes()) != info.CRC:
                    blob = archive.read(source)  # zipfile checks source CRC.
                    temp = video.with_suffix('.part')
                    temp.write_bytes(blob)
                    temp.replace(video)
                output = features / split / (Path(filename).stem + '.npz')
                output.parent.mkdir(parents=True, exist_ok=True)
                item['status'] = save_features(video, output, label, split, row['Participant ID'], cp)
                item.update(path=str(output), video_sha256=digest(video))
            except Exception as error:
                item.update(status='failed', error=str(error))
            results.append(item)
            atomic_json(report, {'source': URL, 'license': LICENSE, 'items': results})
            print(f'[{i}/{len(rows)}] {split}/{label}: {item["status"]} {item.get("error", "")}', flush=True)
    print(f'Download report: {report}')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-label', type=int, default=10)
    parser.add_argument('--splits', nargs='+', choices=('train', 'val', 'test'), default=['train', 'val'])
    parser.add_argument('--no-auto-train', action='store_true')
    parser.add_argument('--retry-report', type=Path, help='Retry failed local extractions without downloading again.')
    args = parser.parse_args()
    if not 1 <= args.per_label <= 1000:
        parser.error('--per-label must be 1–1000')
    print(f'Official research dataset. License: {LICENSE}', flush=True)
    results = retry_report(args.retry_report) if args.retry_report else download(args.per_label, args.splits)
    if not args.no_auto_train and any(r['status'] in ('saved', 'cached') and r['split'] != 'test' for r in results):
        from save_training import SaveTrainer
        trainer = SaveTrainer()
        trainer.request()
        trainer.finish()
    if any(r['status'] == 'failed' for r in results):
        parser.exit(1, 'Some clips failed; see download report. Successful features are saved.\n')


if __name__ == '__main__':
    main()
