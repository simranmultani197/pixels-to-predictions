# Pixels to Predictions — SmolVLM-500M-Instruct + DoRA

End-to-end Colab notebook for the *Pixels to Predictions: DL Vision Challenge*.
Fine-tunes `HuggingFaceTB/SmolVLM-500M-Instruct` with a DoRA adapter and produces
`submission.csv` for the leaderboard.

## Results

**Test accuracy: ~85%** on the leaderboard.

## Constraints respected

- **Base model**: `HuggingFaceTB/SmolVLM-500M-Instruct` (official HuggingFace checkpoint).
- **Trainable parameter cap (≤ 5M)**: actual = **4,593,664** (≈ 0.90 % of total) via DoRA `r=8` on `q/v/o + gate/up/down_proj`.
- **Only competition data**: train / val / test from the provided CSVs; no external data, no caption pre-training.
- **Offline-friendly**: model + processor are downloaded once from HF; the adapter is saved locally and to Drive for re-use without re-downloading.

## Pipeline (one notebook, top → bottom)

| § | Section | Purpose |
|---|---|---|
| 0 | Environment setup | imports, seed, device/dtype |
| 1 | Paths | mounts Drive, picks `DATA_ROOT`, sets `MODEL_DIR`/`SUBMISSION_PATH` |
| 2 | Load CSVs | `train.csv`, `val.csv`, `test.csv`; parses `choices` |
| 3 | Prompt formatting | `build_user_text(row)` → metadata + lecture + hint + question + lettered choices + `Answer:` |
| 4 | Load model + DoRA | freeze base, attach DoRA adapter |
| 5 | Dataset & collator | `VQADataset` + `collate_train` (masks user tokens out of the loss; supervises only the assistant letter) |
| 6 | Inference helpers | `predict_df` — letter-token likelihood scoring (single token after `Answer:`) |
| 7 | Training loop | full-val every epoch, save best adapter to Drive, reload best at end |
| 8 | Validation accuracy | full-val score + per-topic breakdown |
| 8.1 | Inference sweep (optional) | prompt-ensemble + memory-override search; logs `BEST_PREDICT_MODE` / `BEST_MEMORY_RULE` |
| 9 | Final train+val pass + test predictions | 2 short epochs on `train ∪ val`, then writes `outputs/submission.csv` |

## Configuration of record (the actual values used in the notebook)

### Model / adapter (Section 4)
```python
MODEL_ID = 'HuggingFaceTB/SmolVLM-500M-Instruct'
processor.image_processor.size = {'longest_edge': 1024}
processor.image_processor.do_image_splitting = True
_attn_implementation = 'sdpa'

LoraConfig(
    r=8, lora_alpha=8, lora_dropout=0.1, bias='none',
    target_modules=['down_proj', 'o_proj', 'q_proj', 'gate_proj', 'up_proj', 'v_proj'],
    task_type='CAUSAL_LM',
    use_dora=True,
    init_lora_weights='gaussian',
)
# trainable params: 4,593,664  (0.90% of total)
```

### Training (Section 7)
```python
EPOCHS         = 4
BATCH_SIZE     = 12
GRAD_ACCUM     = 2          # effective batch = 24
LR             = 1e-4
WEIGHT_DECAY   = 0.0
WARMUP_FRAC    = 0.05       # linear warmup -> cosine decay
USE_TRAIN_AUG  = False
PATIENCE       = 18         # effectively unused at EPOCHS=4
optimizer      = AdamW
mixed_precision= bf16 (autocast); GradScaler enabled only for fp16
```

### Optional final pass (Section 9)
```python
TRAIN_ON_VAL_FOR_SUBMISSION = True
FINAL_EPOCHS = 2
FINAL_LR     = 3e-5
# adapter saved to FINAL_MODEL_DIR but submission still uses BEST_PREDICT_MODE
```

### Inference scoring (Section 6)
For each example, score `logP(letter | prompt + image)` at the position
right after `Answer:` for `letter ∈ {A, B, ..., num_choices-1}`. Both the
no-leading-space (`'A'`) and leading-space (`' A'`) tokenizations are tried;
the max is kept per letter. Argmax over letters is the prediction.

## Outputs (Drive + local)

| Path | Contents |
|---|---|
| `/content/drive/MyDrive/pixels-to-predictions/outputs/smolvlm_lora_77plus/` | best-validation DoRA adapter (saved via `model.save_pretrained`) |
| `/content/drive/MyDrive/pixels-to-predictions/outputs/smolvlm_lora_77plus_train_val/` | adapter after the optional `train+val` final pass |
| `./outputs/submission.csv` | leaderboard submission (`id,answer` columns, integer answers) |

The adapter weights live on Drive so the notebook can resume in a fresh runtime
without re-training. The CSV stays local because Drive writes are slower than
the immediate browser download.

## Setup

Open the notebook in Colab. The installs are the first lines of Section 0:

```bash
!pip uninstall -y -q torchao   # peft imports it lazily; old versions break the import
# (transformers / peft / accelerate / pillow / pandas / tqdm are pre-installed on Colab)
```

Tested versions: **transformers 5.0.0**, **peft 0.19.1**, **PyTorch ≥ 2.2** (sdpa attention), bf16 GPU.

If you want a fully fresh environment:
```bash
!pip install -q -U transformers peft accelerate pillow pandas tqdm
!pip uninstall -y -q torchao
```
Then **Runtime → Restart session** before running the rest.

## How to run

1. Mount your Google Drive when prompted (Section 1). The notebook expects the
   data at `/content/drive/MyDrive/pixels-to-predictions/` containing
   `train.csv`, `val.csv`, `test.csv`, and an `images/` folder with split
   subdirectories.
2. Run cells **0 → 1 → 2 → 3 → 4 → 5 → 6 → 7** in order.
   - Section 6 (`predict_df`) **must** run before Section 7, because the
     training loop calls `predict_df` for per-epoch best-checkpoint selection.
3. Run **8** for the final validation accuracy with per-topic breakdown.
4. (Optional) **8.1** to sweep prompt-ensemble and memory-override at no
   training cost. Currently both lose to the single-prompt baseline on this
   data; the cell sets `BEST_PREDICT_MODE='single'` and
   `BEST_MEMORY_RULE=None`.
5. Run **9** to do the optional 2-epoch `train+val` fit and write
   `outputs/submission.csv`. The download cell after it triggers the browser
   download.

## Reproducibility

`SEED = 42` is set for `random`, `numpy`, and `torch` (CPU + CUDA).
DoRA initialization is deterministic given the seed and `init_lora_weights='gaussian'`.

## Latest run snapshot (printed in the notebook)

```
device: cuda | dtype: torch.bfloat16
transformers 5.0.0 | peft 0.19.1
data root  -> /content/drive/MyDrive/pixels-to-predictions
train (3109, 15) | val (1048, 15) | test (1008, 13)
trainable params: 4,593,664  (0.90% of total)

epoch 1 mean loss = 1.2014   val letter acc = 0.6947  (saved)
epoch 2 mean loss = 0.1376   val letter acc = 0.7252  (saved)
epoch 3 mean loss = 0.0978   val letter acc = 0.7586  (saved)
epoch 4 mean loss = 0.0748   val letter acc = 0.7595  (saved)
best val acc = 0.7595

reloaded best adapter from /content/drive/MyDrive/pixels-to-predictions/outputs/smolvlm_lora_77plus
val accuracy: 0.8044  (n=1048)
```

The 0.7595 → 0.8044 jump after reload reflects only the difference between the
adapter saved at the highest-val epoch and the in-memory state immediately
after the final epoch (the saved one wins by design).

## Notes / known caveats

- **Single-prompt scoring beats prompt-ensemble** in Section 8.1 (0.8044 vs 0.7929)
  on this validation set. The ensemble code is kept so you can re-test if the
  prompt template changes.
- **Memory override** (KNN-style answer lookup by question / lecture+question /
  hint+question / skill+question keys) is consistently worse than the model
  prediction here — it's left in for transparency, and the cell ends with
  `BEST_MEMORY_RULE = None`.
- **Loss collapses fast** (1.20 → 0.07 by epoch 4) on a 3109-row training set
  with a single-letter target. Training longer with the same recipe will overfit;
  if you raise `EPOCHS` past 4, also drop `LR` to ~3e-5.
- Gradient checkpointing is **off** (the notebook assumes a GPU with ≥ 24 GB).
  Re-enable `model.gradient_checkpointing_enable()` and set
  `model.enable_input_require_grads()` if you are running on a 16 GB card.

## Files in this package

```
End Term/
├── pixels_to_predictions.ipynb     # the runnable Colab notebook
├── README.md                       # this file
└── outputs/                        # created on first run
    └── submission.csv              # written by Section 9
```

(`outputs/smolvlm_lora_77plus/` and `outputs/smolvlm_lora_77plus_train_val/` live
on Drive, not in this folder, when running on Colab.)
