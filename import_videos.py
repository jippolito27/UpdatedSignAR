"""Import labeled sign videos, extract landmarks, and train a candidate automatically."""
import argparse
import csv
import json
from pathlib import Path

from active_learning import (BASE, ROOT, STORE, KINDS, active_path, atomic_json,
                             digest, load_model, new_session, raw_digest, save_review, trim_recording)
from save_training import SaveTrainer
import numpy as np


def import_rows(rows, store=STORE, base=BASE, extractor=None):
    """Each row explicitly labels one whole sign; no model-generated labels."""
    _, cp = load_model(active_path(store, base))
    labels = cp["labels"]
    known, sources = {}, {}
    for path in (Path(store) / "sessions").glob("*/*.npz"):
        with np.load(path, allow_pickle=False) as data:
            known[raw_digest({key: data[key] for key in KINDS})] = str(data["gloss"].item())
    for path in (Path(store) / "imports").glob("*.json"):
        for item in json.loads(path.read_text())["items"]:
            if item["status"] == "saved":
                sources[item["video_sha256"]] = item
    sessions, results = {}, []
    for row in rows:
        item = dict(row)
        try:
            video = Path(row["video"]).expanduser().resolve()
            label, split, signer = row["label"].strip(), row["split"], row["signer"].strip()
            if label not in labels:
                raise ValueError(f"Unknown label {label!r}. Choose from: {', '.join(labels)}")
            if split not in ("train", "val", "test") or not signer:
                raise ValueError("Each video needs split=train/val/test and a signer ID.")
            source_hash = digest(video)
            item["video_sha256"] = source_hash
            if source_hash in sources:
                previous = sources[source_hash]
                raise ValueError(f"Video already imported as {previous['label']} in {previous['split']}; do not duplicate across splits.")
            if extractor is None:
                from extract_landmarks import extract_video
                extractor = extract_video
            arrays = trim_recording(extractor(video))
            if arrays["hand_present"].any(axis=1).mean() < .5:
                raise ValueError("Hands visible in fewer than half the frames. Use a clear, trimmed sign clip.")
            fingerprint = raw_digest(arrays)
            if fingerprint in known:
                raise ValueError(f"Recording already exists as {known[fingerprint]}; duplicate rejected.")
            key = (split, signer)
            if key not in sessions:
                sessions[key] = new_session(store, split, signer)
            path = save_review(sessions[key], arrays, label, labels)
            known[fingerprint] = label
            item.update(status="saved", path=str(path), frames=len(arrays["hands"]))
            sources[source_hash] = item
            print(f"Saved {video.name} as {label} ({split})", flush=True)
        except (ValueError, RuntimeError, OSError, KeyError) as error:
            item.update(status="rejected", error=str(error))
            print(f"Rejected {row.get('video')}: {error}", flush=True)
        results.append(item)
    import uuid
    report = Path(store) / "imports" / f"{uuid.uuid4().hex}.json"
    atomic_json(report, {"items": results})
    print(f"Import report: {report}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="One trimmed video containing one complete sign.")
    source.add_argument("--manifest", type=Path, help="CSV: video,label,split,signer. Paths relative to CSV.")
    parser.add_argument("--label", help="The correct word performed in --video.")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--signer")
    parser.add_argument("--store", type=Path, default=STORE)
    parser.add_argument("--features", type=Path, default=ROOT / "features")
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--no-auto-train", action="store_true")
    args = parser.parse_args()
    if args.video:
        if not args.label or not args.signer:
            parser.error("--video requires --label and --signer")
        rows = [dict(video=str(args.video), label=args.label, split=args.split, signer=args.signer)]
    else:
        with args.manifest.open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            if not {"video", "label", "split", "signer"} <= set(reader.fieldnames or []):
                parser.error("CSV requires video,label,split,signer columns")
            rows = list(reader)
        for row in rows:
            row["video"] = str(args.manifest.resolve().parent / row["video"])
    results = import_rows(rows, args.store, args.base)
    saved = [item for item in results if item["status"] == "saved"]
    if not args.no_auto_train and any(item["split"] != "test" for item in saved):
        trainer = SaveTrainer(args.store, args.features, args.base)
        trainer.request()
        trainer.finish()
    if len(saved) != len(results):
        parser.exit(1, f"Imported {len(saved)}/{len(results)} videos; see the report for rejected files.\n")


if __name__ == "__main__":
    main()
