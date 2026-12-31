# Cadrage : ResearchAgent AI

Projet individuel, cours MLOps (TEK-UP). Durée : 15 jours.

## Problème
Répondre à une question à partir de nombreux articles scientifiques est long, et un LLM seul peut inventer des faits ou des références.

## Solution
Un assistant RAG, GraphRAG et agentique qui répond avec des citations exactes (article, section, page).

## Corpus
Thème : RAG et LLM (arXiv, en anglais). 50 articles. Texte et tableaux.

## Type de problème ML
Reranking : classer les passages selon leur pertinence pour une question (fine-tuning).

## Métriques de succès (cibles initiales)
| Métrique | Cible |
|---|---|
| Recall@5 | >= 0,75 |
| Recall@10 | >= 0,85 |
| MRR | >= 0,65 |
| Faithfulness | >= 0,85 |
| Answer relevancy | >= 0,80 |
| Citation accuracy | >= 0,90 |
| Latence p95 | RAG <= 10 s, agentique <= 30 s |

Ces cibles seront ajustées après la première baseline (jour 5).

## Hors périmètre
Figures, multilingue, déploiement cloud.
