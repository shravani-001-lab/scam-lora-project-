import argparse
import contextlib
import io
from pathlib import Path

import torch
from peft import AutoPeftModelForSequenceClassification
from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

DEFAULT_ID2LABEL = {0: "Legit", 1: "Scam"}


def latest_adapter(outputs_dir: Path) -> Path:
    runs = sorted([p for p in outputs_dir.glob("run_*") if p.is_dir()], reverse=True)
    if not runs:
        raise FileNotFoundError(f"No run found in {outputs_dir}")
    adapter = runs[0] / "adapter"
    if not adapter.exists():
        raise FileNotFoundError(f"Missing adapter folder: {adapter}")
    return adapter


def parse_args():
    parser = argparse.ArgumentParser(description="Scam/Legit prediction using LoRA adapter")
    parser.add_argument("--text", required=True, help="Message text")
    parser.add_argument("--adapter-dir", default="", help="Adapter directory. Defaults to latest outputs/run_*/adapter")
    parser.add_argument("--outputs-dir", default="outputs")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    adapter_dir = Path(args.adapter_dir) if args.adapter_dir else latest_adapter(Path(args.outputs_dir))

    old_verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
        model = AutoPeftModelForSequenceClassification.from_pretrained(adapter_dir)
    hf_logging.set_verbosity(old_verbosity)
    model.eval()

    inputs = tokenizer(args.text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
    pred_id = int(torch.argmax(probs).item())
    confidence = float(probs[pred_id].item())
    raw_label = model.config.id2label.get(pred_id, str(pred_id))
    label = raw_label
    if raw_label.startswith("LABEL_"):
        label = DEFAULT_ID2LABEL.get(pred_id, raw_label)

    print(f'Input: "{args.text}"')
    print(f"Output: {label} ({confidence:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
