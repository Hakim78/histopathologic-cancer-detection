# Copilote sourcé de Pathos Pro : image légère, sans modèle de langage ni GPU.
#
# Elle contient le socle déterministe (fiche de faits, validateur, garde, journal) et le service web.
# Le modèle de langage tourne ailleurs, derrière une URL compatible OpenAI (service « inference » du
# docker-compose, ou serveur de l'hôpital). Construire depuis la racine du dépôt :
#
#   docker build -f deploiement/copilote/Dockerfile -t pathos-copilote:0.1.0 .

FROM python:3.12-slim-bookworm

RUN pip install --no-cache-dir fastapi==0.115.0 "uvicorn[standard]==0.30.0" pydantic==2.12.5 requests==2.32.5 langfuse==4.17.0

# copilote.py calcule ses chemins depuis la racine du dépôt (journal/, pathos/serveur.py pour les
# limites déclarées) : on reproduit cette arborescence sous /app.
WORKDIR /app/experiments/copilote_llm/prototype
COPY experiments/copilote_llm/prototype/copilote.py experiments/copilote_llm/prototype/savoir.py \
     experiments/copilote_llm/prototype/banc_validateur.py experiments/copilote_llm/prototype/banc_validateur.jsonl \
     experiments/copilote_llm/prototype/lot_evaluation.json experiments/copilote_llm/prototype/reference_garde_fous.json \
     experiments/copilote_llm/prototype/service.py experiments/copilote_llm/prototype/competences.py \
     experiments/copilote_llm/prototype/traces.py ./
# La recherche documentaire : le code seulement ; l'index (corpus/) est monté, il n'entre pas dans l'image.
COPY experiments/copilote_llm/prototype/recherche/*.py experiments/copilote_llm/prototype/recherche/sources.json ./recherche/
COPY experiments/copilote_llm/prototype/referentiels/ ./referentiels/
COPY experiments/copilote_llm/prototype/competences/ ./competences/
# Seulement lu comme texte (constante LIMITES), jamais importé : le copilote ne dépend pas du serveur.
COPY pathos/serveur.py /app/pathos/serveur.py

RUN useradd --create-home --uid 10002 copilote \
    && mkdir -p /app/journal /var/lib/copilote \
    && chown -R copilote:copilote /var/lib/copilote
USER copilote

ENV PYTHONUNBUFFERED=1 \
    COPILOTE_JOURNAL=/var/lib/copilote/journal_copilote.jsonl \
    COPILOTE_JOURNAL_LOGICIEL=/app/journal/pathos_audit.db \
    COPILOTE_SAVOIR=aucun

EXPOSE 8100

# En bonne santé = autotest des garde-fous réussi (sinon /sante répond 503).
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request, sys; urllib.request.urlopen('http://127.0.0.1:8100/sante', timeout=4); sys.exit(0)"

CMD ["python", "-m", "uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8100"]
