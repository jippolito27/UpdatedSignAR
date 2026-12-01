"""Unified entry point: setup, teach, import, download, train, live, status, test."""
import argparse
import copy
import json
from pathlib import Path
import runpy
import sys
import uuid


def setup(store=None, base=None):
    import torch
    from active_learning import STORE, BASE, active_path, atomic_json, digest, load_model
    from temporal_model import TemporalSignModel
    store, base = Path(store or STORE), Path(base or BASE)
    parent = active_path(store, base)
    old, cp = load_model(parent)
    if cp.get('architecture') == TemporalSignModel.architecture:
        print(f'V3 already installed: {parent}')
        return parent
    model = TemporalSignModel(cp['input_size'], len(cp['labels']))
    model.baseline.load_state_dict(old.state_dict())
    old.eval()
    model.eval()
    with torch.inference_mode():
        probe = torch.randn(2, cp['steps'], cp['input_size'])
        torch.testing.assert_close(model(probe), old(probe), rtol=0, atol=0)
    run = store / 'runs' / uuid.uuid4().hex
    run.mkdir(parents=True)
    migrated = copy.copy(cp)
    migrated.update(architecture=model.architecture, state_dict=model.state_dict())
    path = run / 'model.pt'
    torch.save(migrated, path)
    atomic_json(run / 'migration.json', {'kind': 'behavior_preserving_v3_migration',
                'parent': str(parent.resolve()), 'parent_sha256': digest(parent),
                'model_sha256': digest(path), 'labels': cp['labels'],
                'note': 'Temporal branch starts at zero. This is not an accuracy improvement claim.'})
    atomic_json(store / 'active.json', {'run': run.name, 'sha256': digest(path)})
    print(f'V3 ready: {path}\nVocabulary: {", ".join(cp["labels"])}')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog='Pass --help after a mode for its options.')
    parser.add_argument('mode', choices=('setup', 'teach', 'import', 'download', 'train', 'live', 'status', 'test', 'check-live'))
    args = parser.parse_args(sys.argv[1:2])
    rest = sys.argv[2:]
    if args.mode == 'setup':
        if rest:
            parser.error('setup takes no extra arguments')
        setup()
        return
    scripts = {'check-live': 'check_live_training', 'teach': 'teach_signar', 'import': 'import_videos', 'download': 'download_training',
               'live': 'live_signar', 'train': 'active_learning',
               'status': 'active_learning', 'test': 'active_learning'}
    prefix = {'train': ['train'], 'status': ['status'], 'test': ['evaluate-test']}.get(args.mode, [])
    sys.argv = [scripts[args.mode] + '.py'] + prefix + rest
    runpy.run_module(scripts[args.mode], run_name='__main__')


if __name__ == '__main__':
    main()
