# ResearchAgent AI

Assistant de recherche scientifique (Agentic RAG et GraphRAG) qui répond à partir d'un corpus d'articles arXiv avec des citations.

Projet MLOps, TEK-UP. Enseignante : Sonia Gharsalli. Réalisé par Nourhene Ben Abdallah.

## Sommaire

- [État d'avancement](#état-davancement)
- [Fonctionnement](#fonctionnement)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Pipeline de données](#pipeline-de-données)
- [Évaluation et résultats](#évaluation-et-résultats)
- [Suivi MLflow](#suivi-mlflow)
- [Tests et CI](#tests-et-ci)
- [Structure du dépôt](#structure-du-dépôt)
- [Limites connues](#limites-connues)
- [Feuille de route](#feuille-de-route)
- [Graphe de connaissances](#graphe-de-connaissances-jour-7)

## État d'avancement

| Jour | Thème | Réalisé |
|---|---|---|
| 1 | Cadrage | Dépôt, structure, branches, pre-commit, CI |
| 2 | Données | 120 PDF arXiv collectés, versionnés avec DVC |
| 3 | Parsing et EDA | 120/120 PDF parsés avec Docling, notebook d'EDA |
| 4 | Chunking et index | 3 859 chunks, embeddings bge-m3, recherche hybride Qdrant |
| 5 | Baseline RAG | Réponses citées, benchmark, métriques dans MLflow |
| 6 | Reranker | Fine-tuning évalué, reranking, MLflow Model Registry |
| 7 à 15 | Graphe, agents, API, déploiement, monitoring | À faire |

## Fonctionnement

```mermaid
flowchart LR
    A[API arXiv] --> B[PDF]
    B --> C[Parsing Docling]
    C --> D[Chunking par section]
    D --> E[Embeddings bge-m3]
    E --> F[(Qdrant)]
    Q[Question] --> F
    F -->|10 passages| R[Reranker]
    R -->|3 passages| L[LLM via Ollama]
    L --> S[Réponse citée]
```

| Composant | Choix actuel |
|---|---|
| Embeddings | `BAAI/bge-m3` (dense et sparse) |
| Recherche | Qdrant hybride, fusion RRF |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM (dev) | `qwen3.5:0.8b-q8_0` via Ollama (`configs/dev.yaml`) |
| Données | DVC |
| Expériences | MLflow |

## Installation

Les commandes sont données pour Windows (`cmd`).

### Prérequis

- Python 3.11 ou plus
- Git
- Docker Desktop (pour Qdrant)
- [Ollama](https://ollama.com)

### Environnement

```bat
git clone https://github.com/Nourhene-Ben-Abdallah/ResearchAgent-AI.git
cd ResearchAgent-AI
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[ml,ui,dev]"
copy .env.example .env
```

Remplacez les mots de passe d'exemple dans `.env`. Ce fichier ne doit pas être committé.

### Données

```bat
pip install "dvc[s3]"
dvc pull
```

Le remote DVC est un bucket privé : ses identifiants doivent être configurés localement (`.dvc/config.local`).

### Services

```bat
docker volume create models_data
docker compose up -d qdrant
ollama pull qwen3.5:0.8b-q8_0
```

## Utilisation

### Indexer les chunks

Nécessite `data/processed/embeddings.jsonl`. La collection existante est supprimée puis recréée.

```bat
python -m researchagent.indexing.qdrant_store
```

### Tester la recherche

```bat
python -m researchagent.indexing.qdrant_store --query "What is retrieval augmented generation?"
```

### Poser une question

```bat
python -m researchagent.agents.synthesis "What is retrieval augmented generation?"
```

| Option | Effet |
|---|---|
| `--candidates N` | Nombre de passages à reclasser (10 par défaut) |
| `--no-rerank` | Désactive le reranker |

Au premier lancement, le reranker doit être téléchargé. Ensuite, `set HF_HUB_OFFLINE=1` permet de travailler avec le cache local.

Choix du reranker, par ordre de priorité : la variable `RERANKER_MODEL`, le dossier `artifacts/reranker`, puis `cross-encoder/ms-marco-MiniLM-L-6-v2`.

## Pipeline de données

| Étape | Commande | Sortie |
|---|---|---|
| Collecte | `python -m researchagent.ingestion.collect` | `data/raw/` et `inventory.csv` |
| Parsing | `python -m researchagent.ingestion.parse` | `data/interim/parsed/` |
| Chunking | `python -m researchagent.ingestion.chunk` | `data/processed/chunks.jsonl` |
| Embeddings | `python -m researchagent.indexing.embed` | `data/processed/embeddings.jsonl` |
| Paires d'entraînement | `python -m researchagent.training.build_pairs` | `pairs.jsonl`, `pairs_val.jsonl` |

- La requête arXiv, le nombre d'articles (120) et le chunking (400 mots, recouvrement de 60) sont définis dans `params.yaml`.
- `parse` accepte `--limit N` pour un essai. Les PDF mal extraits sont copiés dans `data/quarantine/`.
- Les embeddings du corpus ont été calculés sur Kaggle (GPU).

Les étapes jusqu'aux embeddings se rejouent avec :

```bat
dvc repro embed
```

Évitez `dvc repro` sans argument en local : il lancerait aussi l'entraînement, prévu pour un GPU Kaggle.

### Expérimentation : fine-tuning de bge (Kaggle, non retenu)

1. Générer `pairs.jsonl` et `pairs_val.jsonl` (QASPER).
2. Exporter les candidats du benchmark : `python scripts\export_candidates.py`.
3. Déposer les trois fichiers en entrée d'un notebook Kaggle avec GPU.
4. Exécuter `src/researchagent/training/train_reranker.py`.

Les poids, les métriques et la base MLflow sont écrits dans `/kaggle/working`.

## Évaluation et résultats

Benchmark : 44 questions avec passages de référence (`data/benchmark/`).

```bat
python -m researchagent.evaluation.retrieval_metrics
python scripts\eval_reranker.py
```

### Baseline hybride, sans reranker

| Niveau | Recall@5 | Recall@10 | MRR |
|---|---|---|---|
| Passage | 0,83 | 0,86 | 0,58 |
| Article | 0,95 | 0,95 | 0,96 |

Latence de recherche p95 : 4,1 s.

### Choix du reranker

| Modèle | Environnement | Candidats | MRR | Recall@5 |
|---|---|---|---|---|
| Aucun | local | 10 | 0,59 | 0,83 |
| MiniLM-L-6-v2 | local | 10 | 0,64 | 0,78 |
| MiniLM-L-6-v2 | local | 30 | 0,62 | 0,76 |
| bge-reranker-v2-m3 | Kaggle | 30 | **0,67** | **0,83** |

**Modèle retenu : MiniLM-L-6-v2 avec 10 candidats.** Il tourne sur un PC de 8 Go sans GPU, contrairement à bge. En contrepartie, il est un peu moins précis, et son MRR (0,64) reste juste sous la cible.

Cibles du projet : Recall@5 ≥ 0,75 et MRR ≥ 0,65. Avec 44 questions, les petits écarts ne sont pas concluants.

### Fine-tuning de bge-reranker-v2-m3

| Version | MRR validation (QASPER) | MRR benchmark |
|---|---|---|
| Pré-entraîné | 0,66 | **0,67** |
| Fine-tuné v1 | 0,87 | 0,24 |
| Fine-tuné v2 | 0,82 | 0,48 |

Les versions fine-tunées progressent sur QASPER mais régressent sur le benchmark : elles n'ont pas été promues. Le fine-tuning a utilisé QASPER seul, sans PeerQA.

### Latence

| Mesure | Valeur |
|---|---|
| Reranking bge, GPU T4, 10 candidats | 0,82 s (médiane) |
| Reranking bge, GPU T4, 30 candidats | 2,64 s (médiane) |
| Chaîne locale avec MiniLM | environ 69 s (recherche 33,5 s, reranking 3,0 s, génération 32,6 s) |

Les temps sur GPU utilisent des passages factices. Le temps local vient d'un seul essai à froid, chargement des modèles compris : ce n'est pas un p95.

## Suivi MLflow

```bat
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

Ouvrir http://127.0.0.1:5001.

- Expérience `retrieval` : baseline.
- Expérience `reranker` : modèle pré-entraîné et deux fine-tunings.
- Registry `reranker` : version `@staging` (référence vers `ms-marco-MiniLM-L-6-v2`).

`python -m researchagent.training.register` recrée ces entrées à partir des valeurs relevées sur Kaggle, écrites dans le script. Chaque exécution ajoute des runs et une version.

## Tests et CI

```bat
ruff check src tests
pytest tests/unit tests/integration
```

GitHub Actions exécute ces deux commandes à chaque push et pull request.

## Structure du dépôt

```text
configs/            configurations dev, staging, prod et prompts
data/               données suivies par DVC
docker/             Dockerfiles
docs/               cadrage, architecture, déploiement, monitoring
flows/              flows d'orchestration
monitoring/         Prometheus et Grafana
notebooks/          EDA et retrieval
reports/            métriques et rapports
scripts/            évaluation, export, utilitaires
src/researchagent/
  ingestion/        collecte, parsing, chunking
  indexing/         embeddings, Qdrant et recherche hybride
  retrieval/        reranking, routeur
  training/         paires, fine-tuning, registry
  evaluation/       métriques
  agents/           synthèse (les autres agents sont à venir)
  graph/            graphe de connaissances (jour 7)
  api/              API FastAPI (jour 10)
tests/              tests unitaires, d'intégration et de charge
ui/                 interface Streamlit (jour 10)
```

## Limites connues

- Avec MiniLM, le Recall@5 baisse (0,78 contre 0,83 sans reranking) même si le MRR progresse.
- Avec 8 Go de RAM, `bge-m3` peut planter si la mémoire est occupée.
- La latence locale dépasse largement la cible de 10 s.
- Le LLM de développement est très petit : certaines réponses sont circulaires ou sans citation valide.
- La fidélité des réponses et l'exactitude des citations ne sont pas encore mesurées.
- L'application reclasse 10 passages et en garde 3, alors que la conception prévoit 30 puis 5.

## Feuille de route

| Jour | Travail |
|---|---|
| 8 | GraphRAG |
| 9 | Agents LangGraph |
| 10 | API FastAPI et interface Streamlit |
| 11 | Pipeline DVC complet et Docker |
| 12 | Orchestration Prefect |
| 13 | CI/CD/CT |
| 14 | Monitoring |
| 15 | Benchmark final et livraison |


## Graphe de connaissances (jour 7)

Le graphe Neo4j relie les articles, leurs auteurs, les méthodes, les tâches et les datasets.

```mermaid
flowchart LR
    C[Chunks] --> G[GLiNER : entités]
    G --> L[Qwen2.5-3B : relations]
    L --> F[Filtrage par règles]
    F --> V[Vérification des relations]
    V --> N[(Neo4j)]
    I[inventory.csv] --> N
```

| Composant | Choix |
|---|---|
| Entités | `urchade/gliner_medium-v2.1` (Method, Dataset, Metric, Task) |
| Relations | `Qwen/Qwen2.5-3B-Instruct`, limité aux entités trouvées par GLiNER |
| Base | Neo4j |
| Relations du graphe | `WRITTEN_BY`, `PROPOSES`, `ADDRESSES`, `EVALUATED_ON` |

### Exécution

Ajouter `NEO4J_URI`, `NEO4J_USERNAME` et `NEO4J_PASSWORD` dans `.env`.

L'extraction a été lancée sur Kaggle (GPU) :

```bash
python extract.py --input chunks.jsonl --output entities.jsonl --papers 15
python relations.py --chunks chunks.jsonl --entities entities.jsonl --output relations.jsonl
```

Puis en local, avec les fichiers dans `data/processed/` :

```bat
python filter_proposes.py
python apply_review.py
python -m researchagent.graph.neo4j_store
```

`apply_review.py` lit `relations_controle_final.csv`, propre à cette extraction : après une nouvelle extraction, il faut refaire le contrôle.

Le chargement n'efface pas les anciennes relations. Avant de recharger, exécuter dans Neo4j Browser :

```cypher
MATCH ()-[r:PROPOSES|ADDRESSES|EVALUATED_ON]->() DELETE r;
```

### Résultats

Le graphe contient 120 articles et 644 auteurs. Les relations sémantiques couvrent 15 articles.

| Étape | Relations |
|---|---|
| Extraction brute | 289 |
| Après filtrage par règles | 45 |
| Après correction | 28 |

| Type | Précision après filtrage | Relations gardées |
|---|---|---|
| `PROPOSES` | 8/8 (100 %) | 8 |
| `ADDRESSES` | 11/19 (58 %) | 11 |
| `EVALUATED_ON` | 9/18 (50 %) | 9 |
| **Total** | **28/45 (62 %)** | **28** |

L'annotation a été préparée par un LLM à partir des extraits. La vérification manuelle reste à compléter.

### Limites du graphe

- 28 relations sur 15 des 120 articles : la couverture est faible.
- Les règles de filtrage ont été réglées sur ces mêmes articles : la précision est probablement optimiste.
- Le rappel n'est pas mesuré ; le filtre a pu retirer des relations correctes.
- `CITES`, `Result` et `Metric` ne sont pas encore chargés.