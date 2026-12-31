# Architecture

Ingestion (Prefect, Docling) -> Qdrant et Neo4j -> agents LangGraph -> FastAPI -> Streamlit.
MLflow gère les modèles, DVC les données, Prometheus, Grafana et Evidently le monitoring.
