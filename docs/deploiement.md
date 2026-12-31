# Déploiement (local avec Docker Compose)

## Développement
1. `cp .env.example .env` puis changer les mots de passe
2. `make up`
3. `docker compose exec ollama ollama pull qwen3.5:9b` (vérifier le tag)
4. API : http://localhost:8000/docs, UI : http://localhost:8501

## Staging et production (workflow cd.yml)
- Runner GitHub auto-hébergé avec les labels `self-hosted` et `deploy`
- Environnements GitHub `staging` et `production`, secret `ENV_FILE`
- Limite actuelle : les deux stacks partagent la machine et le volume des modèles ; seule l'API est
  mise à jour par le CD. Sur une même machine, les ports fixes (UI, Grafana, MLflow, Prometheus)
  ne permettent pas de lancer les deux stacks au complet : le CD ne démarre que l'API et ses dépendances.

## Rollback
`API_IMAGE=ghcr.io/<depot>/api:<ancien-sha> docker compose -p prod -f docker-compose.yml -f docker-compose.prod.yml up -d api`

## Option cloud
Une VM avec Docker (GPU si nécessaire), mêmes fichiers Compose, avec HTTPS et authentification devant l'API.
