# Scam Message Classification with LoRA (Transformers + PEFT)

Final Project Format (Best)

Dataset (CSV):

```csv
text,label
"Your bank account will be blocked today. Update KYC using this link.",1
"Congratulations! You won ₹5,00,000. Click here to claim now.",1
"Hi, your Amazon order has been shipped and will arrive tomorrow.",0
"Reminder: Your electricity bill is due on 15th Feb.",0
```

Input/Output:

- `text`
- `label` where `1=Scam`, `0=Legit`

Best interview line:

`Input is an SMS/email text and output is binary classification: Scam or Legit with confidence score, using RoBERTa fine-tuned via LoRA adapters.`

The pipeline:

1. Loads CSV dataset
2. Evaluates baseline pretrained model
3. Fine-tunes with LoRA adapters
4. Reports accuracy, precision, recall, F1
5. Saves error examples and LoRA adapter weights
6. Provides inference script returning `Scam/Legit + confidence`

## Setup

```bash
cd "/Users/sau/Documents/New project/scam_lora_project"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset Format

Training CSV (`data/train.csv`) and optional eval CSV (`data/eval.csv`) must contain:

```csv
text,label
"Your bank account will be blocked today. Update KYC using this link.",1
"Congratulations! You won ₹5,00,000. Click here to claim now.",1
"Hi, your Amazon order has been shipped and will arrive tomorrow.",0
"Reminder: Your electricity bill is due on 15th Feb.",0
```

## Train

Using separate train + eval files:

```bash
python src/train.py \
  --train-file data/train.csv \
  --eval-file data/eval.csv \
  --model-name bert-base-uncased \
  --num-train-epochs 3 \
  --lora-target-modules query,value
```

Using only one file (auto split):

```bash
python src/train.py \
  --train-file data/train.csv \
  --model-name roberta-base \
  --validation-size 0.2 \
  --num-train-epochs 3 \
  --lora-target-modules query,value
```

## Outputs

Each run creates `outputs/run_YYYYMMDD_HHMMSS/`:

- `metrics_summary.json` (accuracy/precision/recall/F1 baseline vs finetuned)
- `errors_baseline.csv`
- `errors_finetuned.csv`
- `train_log.jsonl`
- `run_config.json`
- `checkpoints/`
- `adapter/` (LoRA adapter + tokenizer)

## Inference (Scam/Legit + Confidence)

```bash
python src/predict.py --text "This email contains an OTP and suspicious link"
```

Example output:

```text
Input: "This email contains an OTP and suspicious link"
Output: Scam (0.94)
```
