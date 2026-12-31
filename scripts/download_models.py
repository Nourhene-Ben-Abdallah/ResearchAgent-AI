import argparse

from huggingface_hub import snapshot_download

MODELS = ["BAAI/bge-m3", "BAAI/bge-reranker-v2-m3", "urchade/gliner_medium-v2.1"]

parser = argparse.ArgumentParser()
parser.add_argument("--dest", default="/models")
args = parser.parse_args()
for repo in MODELS:
    snapshot_download(repo, cache_dir=f"{args.dest}/hf/hub")
