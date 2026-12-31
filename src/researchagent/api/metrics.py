from prometheus_client import Counter

REQUESTS = Counter("ask_requests_total", "Nombre de questions", ["mode"])
