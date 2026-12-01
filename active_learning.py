"""Reviewed examples, replay training, evaluation and versioned model activation.

Camera dependencies are deliberately absent: training and tests work headlessly.
"""
import argparse
import copy
import hashlib
from io import BytesIO
import json
from pathlib import Path
import uuid

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from trained_models.train_model import SignModel, prepare_video
from trained_models.train_model_v2 import prepare_v2

ROOT = Path(__file__).resolve().parent
STORE = ROOT / "personal_training"
BASE = ROOT / "trained_models/trained_model_v2/seed_7/sign_model.pt"
PREPROCESSORS = {"shoulder_xy_masks_v1": (119, prepare_video),
                 "wrist_shape_motion_v2": (417, prepare_v2)}
KINDS = ("hands", "hand_present", "pose", "pose_present")


class Clip(BytesIO):
    name = "reviewed_clip.npz"


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def active_path(store=STORE, fallback=BASE):
    pointer = Path(store) / "active.json"
    if not pointer.exists():
        return Path(fallback)
    item = json.loads(pointer.read_text())
    path = Path(store) / "runs" / item["run"] / "model.pt"
    if digest(path) != item["sha256"]:
        raise ValueError("Active checkpoint checksum mismatch; restore the saved run.")
    return path


def load_model(path):
    cp = torch.load(path, map_location="cpu", weights_only=True)
    spec = PREPROCESSORS.get(cp.get("preprocessing"))
    if spec is None or cp.get("steps") != 48 or cp.get("input_size") != spec[0]:
        raise ValueError("Unsupported checkpoint preprocessing or feature dimensions.")
    labels = cp["labels"]
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("Checkpoint labels must be nonempty and unique.")
    architecture = cp.get("architecture", "mlp")
    if architecture == "temporal_residual_v3":
        from temporal_model import TemporalSignModel
        model = TemporalSignModel(cp["input_size"], len(labels))
    elif architecture == "mlp":
        model = SignModel(cp["input_size"], len(labels))
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")
    model.load_state_dict(cp["state_dict"], strict=True)
    model.eval()
    return model, cp


def clip_features(arrays, label, preprocessing="shoulder_xy_masks_v1"):
    n = len(arrays["hands"])
    expected = {"hands": (n, 2, 21, 3), "hand_present": (n, 2),
                "pose": (n, 33, 4), "pose_present": (n,)}
    if n < 10:
        raise ValueError("Too few frames; record the complete sign again.")
    for key, shape in expected.items():
        value = np.asarray(arrays[key])
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid {key}: expected finite values with shape {shape}.")
    if any(np.asarray(arrays[k]).dtype != np.dtype(bool)
           for k in ("hand_present", "pose_present")):
        raise ValueError("Presence masks must be boolean.")
    with Clip() as buf:
        np.savez(buf, **{k: arrays[k] for k in KINDS}, gloss=label)
        buf.seek(0)
        return PREPROCESSORS[preprocessing][1](buf)[0]


def trim_recording(arrays):
    """Remove idle lead-in/tail using detected hands, never a predicted label."""
    visible = np.flatnonzero(np.asarray(arrays["hand_present"]).any(axis=1))
    if not len(visible):
        raise ValueError("No signer-associated hands detected.")
    n = len(arrays["hands"])
    start, end = max(0, int(visible[0]) - 5), min(n, int(visible[-1]) + 6)
    return {key: value[start:end] if np.ndim(value) and len(value) == n else value
            for key, value in arrays.items()}


def raw_digest(arrays):
    h = hashlib.sha256()
    for key in KINDS:
        # Canonical types make identical recordings hash equally across dtypes.
        dtype = np.uint8 if "present" in key else np.float32
        a = np.asarray(arrays[key], dtype=dtype)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def new_session(store, split, signer):
    if split not in ("train", "val", "test") or not signer.strip():
        raise ValueError("Choose train, val or test and a nonempty signer ID.")
    session = uuid.uuid4().hex
    folder = Path(store) / "sessions" / session
    folder.mkdir(parents=True)
    atomic_json(folder / "session.json",
                {"id": session, "split": split, "signer": signer.strip()})
    return folder


def save_review(folder, arrays, actual, labels, predicted=None, score=None,
                model_hash=None, recording_seconds=None):
    """Only called after a human confirms the label; never self-label predictions."""
    if actual not in labels:
        raise ValueError(f"Unknown label: {actual}")
    clip_features(arrays, actual)
    timing = {}
    if recording_seconds is not None:
        if not np.isfinite(recording_seconds) or recording_seconds <= 0:
            raise ValueError('Invalid recording duration.')
        timing['recording_seconds'] = float(recording_seconds)
    if predicted is not None and predicted not in labels:
        raise ValueError("Prediction is outside the checkpoint vocabulary.")
    if score is not None and (not np.isfinite(score) or not 0 <= score <= 1):
        raise ValueError("Invalid prediction score.")
    folder = Path(folder)
    session = json.loads((folder / "session.json").read_text())
    fingerprint = raw_digest(arrays)
    # Re-saving an unchanged clip in this session is idempotent.
    dest = folder / f"{fingerprint}.npz"
    if dest.exists():
        raise ValueError("This recording has already been reviewed and saved.")
    temp = dest.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(
            f, **{k: arrays[k] for k in KINDS}, **timing, gloss=actual,
            session=session["id"], split=session["split"], signer=session["signer"],
            reviewed=True, predicted=predicted or "", score=score if score is not None else -1,
            model_sha256=model_hash or "", prediction_available=predicted is not None,
            correct=int(predicted == actual) if predicted is not None else -1)
    temp.replace(dest)
    return dest


def records(feature_root, store, split):
    rows = [(p, "original") for p in sorted((Path(feature_root) / split).glob("*.npz"))]
    for folder in sorted((Path(store) / "sessions").glob("*")):
        meta = json.loads((folder / "session.json").read_text())
        if meta["split"] == split:
            rows.extend((p, "personal") for p in sorted(folder.glob("*.npz")))
    return rows


def load_data(rows, labels, seen, preprocessing="shoulder_xy_masks_v1"):
    xs, ys, domains, manifest = [], [], [], []
    for path, domain in rows:
        with np.load(path, allow_pickle=False) as data:
            arrays = {k: data[k] for k in KINDS}
            label = str(data["gloss"].item())
            if domain == "personal":
                session = json.loads((path.parent / "session.json").read_text())
                if (not bool(data["reviewed"].item())
                        or str(data["session"].item()) != session["id"]
                        or str(data["split"].item()) != session["split"]):
                    raise ValueError(f"Unreviewed example or changed session split: {path}")
            if label not in labels:
                raise ValueError(f"Unknown label {label}: {path}")
            fingerprint = raw_digest(arrays)
            if fingerprint in seen:
                raise ValueError(f"Duplicate recording / split leakage: {path} and {seen[fingerprint]}")
            seen[fingerprint] = str(path)
            xs.append(clip_features(arrays, label, preprocessing))
            ys.append(labels.index(label))
            domains.append(domain)
            manifest.append({"path": str(path.resolve()), "sha256": digest(path), "domain": domain})
    if not xs:
        raise ValueError("No examples found. Restore features/ and record reviewed sessions first.")
    return (torch.from_numpy(np.stack(xs)), torch.tensor(ys, dtype=torch.long),
            np.asarray(domains), manifest)


def metrics(logits, y, labels, threshold=0.8):
    probs = logits.softmax(1)
    confidence, pred = probs.max(1)
    confusion = np.zeros((len(labels), len(labels)), dtype=int)
    for actual, guess in zip(y.tolist(), pred.tolist()):
        confusion[actual, guess] += 1
    support = confusion.sum(1)
    recall = np.divide(confusion.diagonal(), support,
                       out=np.zeros(len(labels), dtype=float), where=support > 0)
    accepted = confidence >= threshold
    return {
        "count": len(y), "accuracy": float((pred == y).float().mean()),
        "macro_recall": float(recall[support > 0].mean()),
        "loss": float(nn.functional.cross_entropy(logits, y)),
        "threshold": threshold, "coverage": float(accepted.float().mean()),
        "accepted_accuracy": float((pred[accepted] == y[accepted]).float().mean()) if accepted.any() else None,
        "per_label": {label: {"count": int(support[i]), "recall": float(recall[i])}
                      for i, label in enumerate(labels)},
        "confusion_matrix": confusion.tolist(),
    }


def evaluate(model, x, y, domains, labels):
    model.eval()
    with torch.inference_mode():
        logits = torch.cat([model(batch) for batch in x.split(64)])
    result = {"all": metrics(logits, y, labels)}
    for name in sorted(set(domains)):
        mask = torch.from_numpy(domains == name)
        result[name] = metrics(logits[mask], y[mask], labels)
    return result


def promotion_reasons(before, after, minimum=3):
    reasons = []
    for domain in sorted((set(before) - {"all"}) | {"personal"}):
        if domain not in after:
            reasons.append(f"Missing {domain} validation examples.")
            continue
        old, new = before[domain], after[domain]
        for label, item in new["per_label"].items():
            if item["count"] < minimum:
                reasons.append(f"{domain}/{label}: need at least {minimum} validation clips.")
            if item["recall"] + 1e-7 < old["per_label"][label]["recall"]:
                reasons.append(f"{domain}/{label}: recall regressed.")
        if new["macro_recall"] + 1e-7 < old["macro_recall"] or new["loss"] > old["loss"] + 0.02:
            reasons.append(f"{domain}: aggregate validation performance regressed.")
    if "personal" in after:
        a, b = before["personal"], after["personal"]
        if b["macro_recall"] <= a["macro_recall"] + 1e-7 and b["loss"] >= a["loss"] - 0.01:
            reasons.append("No measurable personal validation improvement.")
    return reasons


def augment_clip(arrays, rng):
    """One coherent transform per clip; never mirror sign handedness."""
    n = len(arrays["hands"])
    timeline = np.r_[0., np.cumsum(rng.uniform(.65, 1.35, n - 1))]
    indices = np.rint(timeline / timeline[-1] * (n - 1)).astype(int)
    result = {key: value[indices].copy() for key, value in arrays.items()}
    # Small camera roll/zoom/translation, shared by both hands and the body.
    angle = rng.uniform(-.08, .08)
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]], dtype=np.float32)
    scale = rng.uniform(.92, 1.08)
    shift = rng.uniform(-.025, .025, 2)
    for key, mask in (("hands", "hand_present"), ("pose", "pose_present")):
        xy = result[key][..., :2]
        transformed = ((xy - .5) @ rotation.T) * scale + .5 + shift
        present = result[mask]
        xy[present] = transformed[present]
    return result


def hard_example_weights(model, x, y, domains):
    """Refresh difficulty from TRAIN labels only, preserving source/class balance."""
    model.eval()
    with torch.inference_mode():
        probabilities = torch.cat([model(batch).softmax(1) for batch in x.split(64)])
        truth = probabilities.gather(1, y[:, None]).squeeze(1)
        # Bounded 1–3x emphasis avoids one noisy example dominating training.
        difficulty = (1 + 2 * (1 - truth)).cpu().numpy().astype(np.float64)
    weights = np.zeros(len(y), dtype=np.float64)
    targets = y.cpu().numpy()
    for domain in sorted(set(domains)):
        classes = np.unique(targets[domains == domain])
        for label in classes:
            mask = (domains == domain) & (targets == label)
            weights[mask] = difficulty[mask] / (difficulty[mask].sum() * len(classes))
    if not np.isfinite(weights).all():
        raise ValueError("Non-finite hard-example weights; keep the current model.")
    return torch.from_numpy(weights)


def train(args):
    if args.epochs < 1 or args.patience < 1 or not 0 < args.lr <= 0.01:
        raise ValueError("epochs/patience must be positive; learning rate must be in (0, .01].")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    parent = active_path(args.store, args.base)
    model, cp = load_model(parent)
    labels = cp["labels"]
    seen = {}
    tx, ty, td, tm = load_data(records(args.features, args.store, "train"), labels, seen, cp["preprocessing"])
    val_rows = records(args.features, args.store, "val")
    vm = []
    before = {}
    if val_rows:
        vx, vy, vd, vm = load_data(val_rows, labels, seen, cp["preprocessing"])
        before = evaluate(model, vx, vy, vd, labels)
    # Without replay, adapt only the classifier to limit forgetting of learned features.
    if hasattr(model, "configure_training"):
        model.configure_training("original" in td)
    elif "original" not in td:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith("layers.8."))
    anchor = {name: parameter.detach().clone() for name, parameter in model.named_parameters()
              if parameter.requires_grad}
    # Recompute features after time warping raw frames: masks and motion stay consistent.
    augmented = []
    rng = np.random.default_rng(args.seed)
    for item in tm:
        with np.load(item["path"], allow_pickle=False) as data:
            arrays = {key: data[key] for key in KINDS}
            label = str(data["gloss"].item())
        for _ in range(2):
            warped = augment_clip(arrays, rng)
            augmented.append(clip_features(warped, label, cp["preprocessing"]))
    ax = torch.from_numpy(np.stack(augmented))
    tx = torch.cat([tx, ax])
    ty = torch.cat([ty, ty.repeat_interleave(2)])
    td = np.concatenate([td, np.repeat(td, 2)])
    # Reweighted each epoch using current errors, never validation/test labels.
    sampler = WeightedRandomSampler(torch.ones(len(ty), dtype=torch.double),
                                    len(ty), replacement=True)
    loader = DataLoader(TensorDataset(tx, ty), batch_size=16, sampler=sampler)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=args.lr, weight_decay=0.001)
    best, best_loss, stale, best_epoch = copy.deepcopy(model.state_dict()), float("inf"), 0, 0
    history = []
    best_rank = (True, float("inf"), float("inf"))
    # Unvalidated runs are useful candidates, but never auto-activated.
    epoch_limit = args.epochs if val_rows else min(args.epochs, 20)
    for epoch in range(1, epoch_limit + 1):
        sampler.weights = hard_example_weights(model, tx, ty, td)
        model.train()
        total = 0.0
        for x, y in loader:
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(x), y)
            loss = loss + 0.1 * sum((p - anchor[name]).square().sum()
                                    for name, p in model.named_parameters() if p.requires_grad)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(y)
        report = evaluate(model, vx, vy, vd, labels) if val_rows else {}
        val_loss = float(np.mean([value["loss"] for key, value in report.items()
                                  if key != "all"])) if val_rows else total / len(ty)
        history.append({"epoch": epoch, "train_loss": total / len(ty), "val_loss": val_loss if val_rows else None})
        score_name = "validation loss" if val_rows else "training loss (unvalidated)"
        print(f"Epoch {epoch}: loss {total / len(ty):.4f}, {score_name} {val_loss:.4f}", flush=True)
        blockers = promotion_reasons(before, report)
        # Missing coverage can make every epoch ineligible. Still prefer epochs
        # that preserve existing per-label performance over a lower average loss.
        rank = (bool(blockers), sum("regressed" in reason for reason in blockers), val_loss)
        if rank < best_rank:
            best_rank = rank
            best, best_loss, stale, best_epoch = copy.deepcopy(model.state_dict()), val_loss, 0, epoch
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.load_state_dict(best)
    after = evaluate(model, vx, vy, vd, labels) if val_rows else {}
    reasons = promotion_reasons(before, after)
    run = Path(args.store) / "runs" / uuid.uuid4().hex
    run.mkdir(parents=True)
    checkpoint = {k: cp[k] for k in ("labels", "input_size", "steps", "preprocessing")}
    checkpoint.update(state_dict=best, best_epoch=best_epoch, architecture=cp.get("architecture", "mlp"))
    torch.save(checkpoint, run / "model.pt")
    report = {
        "run": run.name, "parent_sha256": digest(parent), "model_sha256": digest(run / "model.pt"),
        "labels": labels, "before": before, "after": after, "promotion_allowed": not reasons,
        "promotion_blockers": reasons, "history": history, "seed": args.seed, "lr": args.lr,
        "train_manifest": tm, "val_manifest": vm,
        "note": "Validation is used for model selection; it is not an unbiased test estimate.",
        "practice_priority": sorted(labels, key=lambda label: after["personal"]["per_label"][label]["recall"]) if "personal" in after else labels,
        "replay_available": "original" in td,
        "hard_example_training": {"refresh": "each_epoch", "difficulty_range": [1, 3],
                                  "balance": "equal_sources_and_classes"},
        "augmentation": {"variants_per_clip": 2, "camera_roll_radians": .08,
                         "scale_range": [.92, 1.08], "translation": .025,
                         "time_warp_range": [.65, 1.35], "mirroring": False},
        "training_mode": "full_replay" if "original" in td else ("temporal_and_classifier" if hasattr(model, "configure_training") else "classifier_only"),
        "validation_scope": sorted(set(before) - {"all"}),
    }
    atomic_json(run / "report.json", report)
    print(f"Saved candidate and report: {run}")
    print("Activation eligible." if not reasons else "Activation blocked:\n- " + "\n- ".join(reasons))
    return run


def activate(store, run_id, base=BASE):
    if Path(run_id).name != run_id:
        raise ValueError("Use the run ID, not a path.")
    run = Path(store) / "runs" / run_id
    report = json.loads((run / "report.json").read_text())
    if promotion_reasons(report["before"], report["after"]):
        raise ValueError("Candidate did not pass the validation gate. See report.json.")
    if digest(run / "model.pt") != report["model_sha256"]:
        raise ValueError("Candidate checkpoint changed after evaluation.")
    if digest(active_path(store, base)) != report["parent_sha256"]:
        raise ValueError("Active model changed; retrain against the current model.")
    for item in report["train_manifest"] + report["val_manifest"]:
        if digest(item["path"]) != item["sha256"]:
            raise ValueError("An evaluated data file changed; retrain before activation.")
    load_model(run / "model.pt")
    atomic_json(Path(store) / "active.json", {"run": run_id, "sha256": report["model_sha256"]})
    print(f"Activated {run_id}. Previous checkpoints are preserved.")


def automatic_training(args):
    """Do not run futile training jobs while the user is still collecting data."""
    _, cp = load_model(active_path(args.store, args.base))
    labels = cp["labels"]
    counts = {}
    for split in ("train", "val"):
        for path, domain in records(args.features, args.store, split):
            with np.load(path, allow_pickle=False) as data:
                label = str(data["gloss"].item())
            key = (split, domain, label)
            counts[key] = counts.get(key, 0) + 1
    if not any(key[0] == "train" for key in counts):
        return {"status": "waiting", "message": "No training clips yet. Import labeled videos or save recordings.",
                "details": ["Use import_videos.py --help or teach_signar.py --split train --signer me"]}
    run = train(args)
    report = json.loads((run / "report.json").read_text())
    if not report["promotion_allowed"]:
        return {"status": "not_improved", "message": "Reviewed train clips are available for personal matching. Neural candidate needs validation or better results before activation.",
                "details": report["promotion_blockers"] + [f"Report: {run / 'report.json'}"]}
    activate(args.store, run.name, args.base)
    return {"status": "activated", "message": "Learned and activated. Live readers pick up the updated model automatically.",
            "details": [f"Report: {run / 'report.json'}"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=STORE)
    parser.add_argument("--features", type=Path, default=ROOT / "features")
    parser.add_argument("--base", type=Path, default=BASE)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    training = sub.add_parser("train")
    training.add_argument("--epochs", type=int, default=100)
    training.add_argument("--patience", type=int, default=15)
    training.add_argument("--lr", type=float, default=0.0001)
    training.add_argument("--seed", type=int, default=42)
    automatic = sub.add_parser("auto-train", help="Train from saved examples and activate only if validation passes.")
    automatic.add_argument("--result", type=Path, required=True)
    automatic.add_argument("--epochs", type=int, default=100)
    automatic.add_argument("--patience", type=int, default=15)
    automatic.add_argument("--lr", type=float, default=0.0001)
    automatic.add_argument("--seed", type=int, default=42)
    activation = sub.add_parser("activate")
    activation.add_argument("run")
    testing = sub.add_parser("evaluate-test")
    testing.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "train":
            train(args)
        elif args.command == "auto-train":
            # This child runs alongside camera inference. Leave CPU time for tracking.
            torch.set_num_threads(2)
            result = automatic_training(args)
            atomic_json(args.result, result)
            print(result["message"])
        elif args.command == "activate":
            activate(args.store, args.run, args.base)
        elif args.command == "evaluate-test":
            path = args.checkpoint or active_path(args.store, args.base)
            model, cp = load_model(path)
            # Detect copied train/val examples without using test for training/selection.
            seen = {}
            for split in ("train", "val"):
                rows = records(args.features, args.store, split)
                if rows:
                    load_data(rows, cp["labels"], seen, cp["preprocessing"])
            x, y, domains, manifest = load_data(
                records(args.features, args.store, "test"), cp["labels"], seen, cp["preprocessing"])
            report = {"model_sha256": digest(path), "metrics": evaluate(model, x, y, domains, cp["labels"]),
                      "manifest": manifest}
            out = args.store / "evaluations" / f"{uuid.uuid4().hex}.json"
            atomic_json(out, report)
            print(json.dumps(report["metrics"], indent=2))
            print(f"Saved: {out}")
        else:
            selected_path = active_path(args.store, args.base)
            print("Active checkpoint:", selected_path)
            _, selected_cp = load_model(selected_path)
            print("Architecture:", selected_cp.get("architecture", "mlp"))
            print("Vocabulary:", ", ".join(selected_cp["labels"]))
            for split in ("train", "val", "test"):
                counts = {}
                for path, domain in records(args.features, args.store, split):
                    with np.load(path, allow_pickle=False) as d:
                        key = f"{domain}/{str(d['gloss'].item())}"
                        counts[key] = counts.get(key, 0) + 1
                print(split, json.dumps(counts, sort_keys=True))
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        if args.command == "auto-train":
            atomic_json(args.result, {
                "status": "error", "message": "Training failed; saved examples are preserved.",
                "details": [str(error)],
            })
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
