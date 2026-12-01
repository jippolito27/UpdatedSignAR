# Train SignAR with videos or camera recordings

For the new temporal model, signer tracking, full-frame recording and official
online data downloads, start with the [V3 guide](V3.md).

Before V3 setup, training starts from the existing V2 seed-7 checkpoint (85.8% on the historical
190-clip test set), or your activated model. That historical result is not a
measurement of the new training workflow or live-camera accuracy.

## Import a video and train

Activate your Python environment, then run:

```sh
python import_videos.py --video /path/to/hello.mp4 --label HELLO --signer me
```

Use one trimmed, complete sign per video. The label must be the correct word,
exactly as written in the checkpoint vocabulary. Keep hands and shoulders visible.
Video extraction needs OpenCV, MediaPipe, and the two `.task` files in `models/`.

The command extracts landmarks, saves your labeled example, and runs training.
It prints rejection reasons, training status, and the location of its report.
`--no-auto-train` imports only. Original videos are read without modification;
landmarks and metadata are stored under `personal_training/`.

For a batch, make a CSV with paths relative to the CSV's directory:

```csv
video,label,split,signer
videos/hello_01.mp4,HELLO,train,me
videos/help_01.mp4,HELP,train,me
videos/hello_other_session.mp4,HELLO,val,me
```

```sh
python import_videos.py --manifest clips.csv
```

Import reports list every saved or rejected file. Invalid labels, poor tracking,
and duplicate videos/recordings are rejected. Batch failures do not discard valid
clips; the command exits with a nonzero status if any files were rejected. Training
and validation loaders also reject exact duplicate landmarks across those splits.
Re-encoded or near-duplicate videos require your own review: use separate recording
sessions for validation, and reserve entire signers to measure new-person accuracy.

## Camera collection

```sh
python teach_signar.py --split train --signer me
```

A/D selects the actual word, SPACE records, S saves the selected label, C confirms
a correct prediction, X discards, and Q exits. Saving queues background training.
Use `--split val` or `--split test` for blind collection without displayed guesses.
Test imports/recordings never trigger training. The live reader checks for activated
updates every second, loads them, and clears old prediction history. An explicit
`--checkpoint` pins that reader to its chosen model. Restart an already-running
reader once after installing this code to enable this behavior.

## What changed in training

- Uses V2 wrist-relative hand shape, body-relative position, and motion features;
  training and live inference share the same V2 preprocessing implementation.
- Training no longer requires the missing original `features/` dataset. Without
  replay data, only the final classifier is updated, with a penalty for moving far
  from the parent weights. This limits, but cannot eliminate, forgetting.
- If original training features are restored, they are replayed during full-model
  fine-tuning. Sampling balances classes within each source and weights the
  original and personal sources equally.
- Hard-example training recalculates difficulty every epoch from training labels.
  Confused clips get up to 3x the raw sampling weight of easy clips, normalized
  within each source/class so rare signs and original examples retain coverage.
  Prediction guesses are never automatically assigned as training labels.
- Two augmented variants are generated per training clip: time warping plus small
  camera roll (about 4.6 degrees), zoom (0.92–1.08), and translation (up to 0.025
  in normalized image coordinates). Both hands and body share the transform;
  masks are resampled together and motion is recomputed. No mirroring, reversal,
  or validation augmentation is used. These simulate modest camera variation,
  not unseen signer anatomy or arbitrary 3D viewpoints.
- Validation selects epochs, with priority for candidates passing activation checks.
  Without validation, a run saves an **unvalidated candidate**, capped at 20 epochs.
  It never substitutes training accuracy for validation accuracy.

```sh
python active_learning.py status
python active_learning.py train --epochs 100 --patience 15
```

Manual training saves a candidate without activating it. Every run writes
`personal_training/runs/<run-id>/model.pt` and `report.json`, including data hashes,
training history, training mode, validation scope, before/after metrics, confusion
matrices and activation blockers. Original checkpoints are preserved.

## Training versus activation

A saved example can train successfully while the active reader stays unchanged.
Activation requires separate personal validation data: **at least three clips per
word across the entire vocabulary**, no per-word recall regression, no aggregate
recall regression, loss increase no greater than 0.02, and personal recall gain or
loss decrease greater than 0.01. Available original validation data must also pass
coverage and non-regression checks. Without it, the report only supports claims
about personal validation performance, not the original benchmark.

Collect validation in different sessions:

```sh
python teach_signar.py --split val --signer me
# Or import labeled validation videos:
python import_videos.py --video /path/to/hello_validation.mp4 --label HELLO --signer me --split val
```

Automatic runs activate only candidates passing these checks. Manual activation:

```sh
python active_learning.py activate <run-id>
python live_signar.py
```

These gates are heuristics, not statistical proof. Neural validation compares
against the parent neural model. Use `python evaluate_recognition.py` to measure
the full recognizer, including personal example matching, on fresh test sessions.

## Measure improvement honestly

```sh
python teach_signar.py --split test --signer me
python active_learning.py evaluate-test
```

Test data is never used for gradient updates or activation. Evaluation checks for
exact copies from train/validation and writes a separate report. Repeated model
selection on the test set makes it validation; reserve fresh recordings for the
final measurement. Start with 10–20 varied training clips per word and add examples
of confused pairs. More epochs cannot replace coverage, correct labels or reliable
tracking. This remains a 15-word isolated-sign model, not unrestricted ASL translation.

Software checks (not accuracy measurements):

```sh
python -m unittest discover -s tests -v
```


## Immediate personal recognition

The teaching window, webcam test, live reader and live Unity server now
use `recognition.Recognizer`. It loads the active neural checkpoint and matches
reviewed **train** clips using body-relative hand position, finger shape and
speed-aligned sequence matching. New train saves are available within one second in the live reader. Neural checkpoint
promotion still requires independent validation; saving a candidate is not the
same as activating its neural weights.

Teach signs with:

```sh
.venv/bin/python teach_signar.py --split train --signer me
.venv/bin/python webcam_test.py
```

Select the actual sign with A/D, record a complete sign, and press S to save its
correct label. Record several distinct repetitions per sign. `--split val` and
`--split test` deliberately do **not** teach signs. The webcam test predicts continuously without recording or selecting an intended word.
`--no-auto-train` disables neural training jobs; reviewed train examples still
become available for personal matching. `live_signar.py --checkpoint PATH` pins
a model-only comparison without personal matching or automatic model updates.

Conflicting close matches return UNCERTAIN. Distant examples fall back to the
neural classifier, which also abstains on weak or ambiguous scores. Match radius
and margins are heuristics, not calibrated probabilities. Exact training recall
does not establish accuracy on new recordings, unseen signers, or continuous
sentences. The live rolling window defaults to three seconds, matching recording.

The local November 12 audit found 7 training clips (HELLO and UNDERSTAND), 20
HELLO validation clips, and 88 test clips of other signs. Personal matching
recalled 7/7 training clips and recognized 19/20 HELLO validation clips versus
15/20 with the base recognizer. It did not improve the other test signs, for
which there are no personal training clips. The baseline comparison includes
the same confidence rejection rule. Details are in
`personal_training/evaluations/recognition_audit.json`. No validation or test
recordings were moved into training. Camera operation still needs a live check.

## Live testing (no recording step)

`python webcam_test.py` and `python live_signar.py` open the same continuous
camera reader. `python prediction_server.py` runs that reader and sends current
results to Unity at port 8000. Run one camera reader at a time. Q quits and R
resets; no video files or automatic teaching labels are saved while testing.
The rolling context is three seconds (`--window` changes it); predictions update
at most every 0.25 seconds and need three consistent results. No-hands and
uncertain results clear the previous prediction.

The overlay shows the neural model hash and the number of reviewed train
examples. Teach using `teach_signar.py --split train --signer me`, save the
correct labels, then close teaching and open the webcam test. The same stored
examples and activated neural model are used automatically. New updates are
checked every second while running. A pinned `--checkpoint` deliberately disables
personal examples and follows only that checkpoint.

`python evaluate_recognition.py --split val` or `--split test` reports baseline
versus personalized accuracy for the full recognizer. Reports include per-word
counts, model hashes and example count. No labels from these evaluations teach
the reader. These are complete-clip measurements, not live-stream accuracy.
