# chat_memory

Fine-tuning Llama 3.1 8B Instruct with LoRA/QLoRA to generate date-bounded temporal summaries of multi-session chat histories.

## Why

Long-running conversations with an assistant or contact quickly outgrow raw context windows and lose chronological structure. This project explores giving an LLM structured chat memory by fine-tuning an 8B model to take a timestamped multi-session chat log plus `[START DATE]` and `[END DATE]` markers and output a concise temporal summary covering what happened across sessions and when.

## Timeline

An early Llama 3.1 8B Instruct LoRA fine-tune: work started in September 2024, about two months after Meta released Llama 3.1 (July 2024). LoRA itself dates from 2021; what was new here was applying it to a freshly released 8B model on a student budget, with Claude-generated synthetic training data and rented/hosted GPUs:

- **2024-09-24**: Initial training code skeleton.
- **2024-11-08**: Preprocessed [DialogSum](https://www.kaggle.com/datasets/marawanxmamdouh/dialogsum) conversations with the Anthropic Claude Haiku API into timestamped multi-session conversations + temporal summaries (`training/preprocessing/parse_and_generate.py`); switched output format to JSONL.
- **2024-11-09**: Built Docker setup for training on vast.ai; that run failed due to lack of checkpointing, so training moved to Google Colab Pro for the 8B model.
- **2024-11-12**: Completed the final fine-tuning notebook (`training/train_chat_memory.ipynb`) on Google Colab Pro; merged weights were not uploaded to GitHub due to file size.
- **2024-12-11**: Added ROUGE evaluation (`rouge.py`, `results/`, `rouge_scores_analysis*.csv`) and documentation.

## Architecture

```text
DialogSum CSV (MIT)
  │  training/preprocessing/parse_and_generate.py
  ▼
Claude Haiku synthetic augmentation (multi-session timestamps + temporal summaries)
  │  183 conversations -> 164 train / 19 test
  ▼
JSONL splits (data/train/train.jsonl, data/test/test.jsonl)
  │  training/train_chat_memory.ipynb (PEFT + TRL SFTTrainer on Colab Pro)
  ▼
LoRA/QLoRA SFT on Llama 3.1 8B Instruct (unsloth/Meta-Llama-3.1-8B-Instruct)
  │  test_api.py (streaming inference against HF endpoint)
  ▼
Test inference -> ROUGE evaluation (rouge.py -> rouge_scores_analysis*.csv)
```

### Training Configuration (from `training/train_chat_memory.ipynb`)

- **Base model**: `unsloth/Meta-Llama-3.1-8B-Instruct`
- **LoRA**: `r=32`, `lora_alpha=64`, `lora_dropout=0.1`, `bias="none"`, `target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]`
- **Quantization / precision**: `bitsandbytes` (`BitsAndBytesConfig`) and `prepare_model_for_kbit_training` are included in the notebook for QLoRA workflows; the final Colab training cell loads the base model in `torch.float16` (`fp16=True`, gradient checkpointing enabled) without passing an explicit 4-bit `quantization_config`.
- **Schedule & batching**: `num_train_epochs=10`, `learning_rate=5e-5`, `cosine_with_restarts` (`warmup_ratio=0.1`, `weight_decay=0.05`), `per_device_train_batch_size=1`, `gradient_accumulation_steps=32` (effective batch size 32), `max_seq_length=1024`, `optim="adamw_torch"`, `save_steps=200`, `eval_steps=200`, `load_best_model_at_end=True` (`metric_for_best_model="eval_loss"`).
- **Splits**: 183 augmented conversations total — 164 in `data/train/train.jsonl` (split 90/10 inside the notebook into 148 train / 16 val) and 19 held out in `data/test/test.jsonl`.

## Results

Evaluated with `rouge_score` (`use_stemmer=True`) on **n = 19** held-out test conversations (means over the 19 rows of each CSV):

| Score file (n = 19) | ROUGE-1 P | ROUGE-1 R | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `rouge_scores_analysis2.csv` (cited as the final result in the previous README) | 0.4943 | 0.4790 | **0.4818** | **0.1191** | **0.2407** |
| `rouge_scores_analysis.csv` (unlabeled; both files were committed together on 2024-12-11) | 0.2065 | 0.7060 | 0.3178 | 0.1064 | 0.1462 |

The repo does not record which run produced each file, so neither should be read as a base-model baseline vs. fine-tune comparison. `rouge_scores_analysis.csv` reflects long, recall-heavy summaries (high ROUGE-1 recall `0.7060` vs. low precision `0.2065`), whereas `rouge_scores_analysis2.csv` balances precision (`0.4943`) and recall (`0.4790`).

<!-- TODO: add screenshot/GIF of a sample summary -->

### Known Limitations & What Is Missing

- **No base-model baseline**: Zero-shot Llama 3.1 8B Instruct ROUGE scores are not recorded in the repo (`rouge_scores_analysis.csv` is an unlabeled earlier run and should not be treated as a base-model baseline).
- **No released weights**: Merged 8B checkpoints were too large for GitHub, and the Hugging Face adapter repository referenced in the notebook is private.
- **Large raw CSV in the repo**: `training/preprocessing/no_timestamps.csv` (~11 MB DialogSum export) is committed even though only 183 conversations were used for training/eval; consider replacing it with a download step.
- **Small test set & metric scope**: Only 19 test conversations, evaluated with lexical ROUGE against synthetic reference summaries (no human evaluation or factual-consistency check).

## Credits

Built by Tyler Gilman with George Bikhazi.

## Repo Layout

```text
chat_memory/
├── data/
│   ├── train/train.jsonl                      # 164 augmented training conversations
│   └── test/test.jsonl                        # 19 held-out test conversations
├── results/
│   └── test_truth.jsonl                       # 19 test conversations with reference summaries
├── training/
│   ├── preprocessing/
│   │   ├── no_timestamps.csv                  # DialogSum source CSV (~11 MB, committed in full)
│   │   └── parse_and_generate.py              # DialogSum CSV -> Claude API -> JSONL
│   └── train_chat_memory.ipynb                # Colab Pro LoRA/QLoRA fine-tuning & merge notebook
├── rouge.py                                   # Computes ROUGE-1/2/L stats from results/test_truth.jsonl
├── test_api.py                                # Streams summaries from a Hugging Face inference endpoint
├── rouge_scores_analysis.csv                  # Per-example ROUGE scores (earlier unlabeled run)
├── rouge_scores_analysis2.csv                 # Per-example ROUGE scores (final run)
├── requirements.txt
├── LICENSE
└── .gitignore
```

## How to Run

### 1. Environment setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set credentials via environment variables (never hardcode keys in scripts or notebooks):

```bash
export ANTHROPIC_API_KEY="your-anthropic-key"   # required for preprocessing
export HF_TOKEN="your-huggingface-token"        # required for notebook upload & test_api.py
# Optional: override the inference endpoint used by test_api.py
export HF_ENDPOINT_URL="https://<your-endpoint>/v1/chat/completions"
```

### 2. Synthetic data preprocessing (optional — JSONL splits are already in `data/`)

`training/preprocessing/parse_and_generate.py` reads `ANTHROPIC_API_KEY`, `INPUT_CSV`, `NUM_ROWS_TO_PROCESS`, and `OUTPUT_DIR` from the environment (or a local `.env` beside the script):

```bash
INPUT_CSV=/path/to/dialogsum.csv \
NUM_ROWS_TO_PROCESS=10 \
OUTPUT_DIR=transformed_conversations \
python training/preprocessing/parse_and_generate.py
```

Note: the checked-in script currently specifies `claude-3-opus-20240229`; switch the `model` string to a Haiku model to match the lower-cost bulk augmentation run.

### 3. Training

Open `training/train_chat_memory.ipynb` in Google Colab Pro (or on a local GPU with ~24 GB+ VRAM, updating the `/content/drive/MyDrive/chat_memory` paths to point at local `data/train/train.jsonl` and an output directory).

### 4. Inference & ROUGE evaluation

Stream test predictions from a deployed Hugging Face TGI endpoint against `data/test/test.jsonl`:

```bash
python test_api.py
```

Run ROUGE evaluation (takes no CLI arguments; reads `results/test_truth.jsonl` expecting `generated_summary` and `original_summary` fields per JSONL line, prints summary stats, and writes `rouge_scores_analysis.csv`):

```bash
python rouge.py
```

## Lessons Learned

- **Checkpoint early and persist off-instance**: Running the first 8B fine-tune in Docker on vast.ai without periodic checkpointing meant losing the run when the instance failed. Moving to Colab Pro with `save_steps=200`, `load_best_model_at_end=True`, and Google Drive persistence prevented repeated work.
- **Budget discipline shapes system design**: On a student budget, API token costs for synthetic augmentation and GPU rental hours both matter—using Claude Haiku for bulk data generation and `batch_size=1` with `gradient_accumulation_steps=32` plus gradient checkpointing kept the experiment affordable.
- **Synthetic data is fast to bootstrap, harder to evaluate**: Expanding short DialogSum turns into multi-session timestamped chats made it possible to prototype temporal chat memory quickly, but 164 training / 19 test examples and ROUGE-only scoring without a zero-shot baseline leave generalization and true fine-tuning lift under-measured.

## License

Code in this repository is licensed under the **MIT License** — see [LICENSE](LICENSE).

The upstream [DialogSum](https://www.kaggle.com/datasets/marawanxmamdouh/dialogsum) dataset is **MIT-licensed** by its authors.
