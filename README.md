# ResearchAgent AI
Assistant de recherche scientifique : Agentic RAG et GraphRAG.

## État
Squelette de départ. Fonctionnels : découpage de texte, Recall@K, MRR, `/health`, `/metrics`.
Le reste lève `NotImplementedError` ; `/ask` répond 501.

## Démarrage
```bash
python -m venv .venv && source .venv/bin/activate
make install && make test
```
Docker : voir `docs/deploiement.md`. Données : `git init && dvc init`.
