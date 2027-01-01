"""Fine-tuning du reranker (GPU Kaggle) avec mesure avant et après."""

import json
import os
import random
from pathlib import Path

import mlflow
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

MODEL = os.getenv("BASE_MODEL", "BAAI/bge-reranker-v2-m3")
DATA = Path(os.getenv("DATA_DIR", "/kaggle/input"))
OUT = Path(os.getenv("OUT_DIR", "/kaggle/working"))
EPOCHS, BATCH, LR, MAX_LENGTH, SEED = 2, 8, 2e-5, 512, 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load(name: str) -> list[dict]:
    path = next(DATA.rglob(name))
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def encode(tokenizer, queries: list[str], passages: list[str]):
    return tokenizer(
        queries, passages, padding=True, truncation="only_second", max_length=MAX_LENGTH, return_tensors="pt"
    ).to(DEVICE)


@torch.no_grad()
def rank(model, tokenizer, query: str, passages: list[str]) -> list[int]:
    model.eval()
    scores = []
    for i in range(0, len(passages), 32):
        part = passages[i : i + 32]
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            scores += model(**encode(tokenizer, [query] * len(part), part)).logits.view(-1).float().tolist()
    return sorted(range(len(passages)), key=scores.__getitem__, reverse=True)


def measure(ranked: list[list[bool]], totals: list[int], prefix: str) -> dict:
    """ranked : pertinence des passages dans l'ordre ; totals : nombre de passages pertinents."""
    n = len(ranked)
    return {
        f"{prefix}_mrr": sum(next((1 / i for i, ok in enumerate(r, 1) if ok), 0) for r in ranked) / n,
        f"{prefix}_recall_at_5": sum(sum(r[:5]) / t for r, t in zip(ranked, totals, strict=True)) / n,
    }


def evaluate(model, tokenizer, validation: list[dict], benchmark: list[dict]) -> dict:
    flags = []
    for r in validation:
        passages = r["pos"] + r["neg"]
        order = rank(model, tokenizer, r["query"], passages)
        flags.append([i < len(r["pos"]) for i in order])
    metrics = measure(flags, [len(r["pos"]) for r in validation], "val")
    flags = []
    for r in benchmark:
        order = rank(model, tokenizer, r["query"], [c["text"] for c in r["candidates"]])
        flags.append([r["candidates"][i]["chunk_id"] in r["relevant"] for i in order])
    metrics |= measure(flags, [len(r["relevant"]) for r in benchmark], "bench")
    return {k: round(v, 4) for k, v in metrics.items()}


def main() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)
    train, validation, benchmark = load("pairs.jsonl"), load("pairs_val.jsonl"), load("candidates.jsonl")
    examples = [(r["query"], p, float(label)) for r in train for label, key in ((1, "pos"), (0, "neg")) for p in r[key]]
    print(f"{len(examples)} paires sur {DEVICE}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).to(DEVICE)
    mlflow.set_tracking_uri(f"sqlite:///{(OUT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("reranker")

    with mlflow.start_run(run_name="finetuning-qasper"):
        mlflow.log_params({"model": MODEL, "epochs": EPOCHS, "batch": BATCH, "lr": LR, "pairs": len(examples)})
        before = evaluate(model, tokenizer, validation, benchmark)
        print("AVANT", before)
        mlflow.log_metrics({f"before_{k}": v for k, v in before.items()})

        steps = EPOCHS * -(-len(examples) // BATCH)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
        scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
        scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
        loss_fn = torch.nn.BCEWithLogitsLoss()
        for epoch in range(EPOCHS):
            random.shuffle(examples)
            model.train()
            total = 0.0
            for i in range(0, len(examples), BATCH):
                queries, passages, labels = zip(*examples[i : i + BATCH], strict=True)
                with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                    logits = model(**encode(tokenizer, list(queries), list(passages))).logits.view(-1)
                    loss = loss_fn(logits, torch.tensor(labels, device=DEVICE))
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                total += loss.item() * len(labels)
                if i // BATCH % 100 == 0:
                    print(f"époque {epoch + 1} pas {i // BATCH} loss {loss.item():.4f}")
            mlflow.log_metric("train_loss", total / len(examples), step=epoch)

        after = evaluate(model, tokenizer, validation, benchmark)
        print("APRÈS", after)
        mlflow.log_metrics({f"after_{k}": v for k, v in after.items()})
        model.half().save_pretrained(OUT / "reranker")  # fp16 : environ 1,1 Go au lieu de 2,3
        tokenizer.save_pretrained(OUT / "reranker")
        report = {"before": before, "after": after}
        (OUT / "reranker_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
