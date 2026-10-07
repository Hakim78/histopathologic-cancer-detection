# Pathos Pro : image de deploiement local.
#
# Pourquoi une image
# ------------------
# OpenSlide n'est pas une bibliotheque Python : c'est une bibliotheque systeme qui
# demande libopenslide, ses codecs et leurs dependances. C'est la premiere chose qui
# casse une installation dans un laboratoire, et c'est exactement ce qu'une image
# resout. Le reste (versions de Python, de PyTorch, de FastAPI) devient reproductible
# par la meme occasion.
#
# Ce que l'image NE contient PAS, deliberement
# --------------------------------------------
# Les poids du modele et les lames. Les premiers pesent 113 Mo et vivent hors du depot ;
# les secondes sont des donnees de patients et n'ont rien a faire dans une couche
# d'image, qui se copie, se pousse et se conserve. Les deux sont MONTES a l'execution.
#
# Une image qui embarquerait des lames serait un incident de confidentialite en attente.

FROM python:3.12-slim-bookworm

# Bibliotheques systeme d'OpenSlide. `--no-install-recommends` evite d'embarquer un
# environnement graphique complet pour trois codecs.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libopenslide0 \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch depuis l'index CPU : la roue CUDA pese plusieurs gigaoctets et ne sert a rien
# ici, le moteur d'inference etant explicitement configure pour le processeur.
# requirements-serveur.txt et non requirements.txt : ce dernier sert a l'entrainement et ne
# contient ni FastAPI ni uvicorn (l'image ne demarrait pas, audit du 5 octobre 2026).
COPY requirements-serveur.txt .
RUN pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements-serveur.txt

# model.py definit l'architecture que charge pathos/modele.py.
COPY model.py ./
COPY pathos/ ./pathos/

# Utilisateur non privilegie. Un logiciel qui lit des donnees de sante ne tourne pas
# en root, meme dans un conteneur.
RUN useradd --create-home --uid 10001 pathos \
    && mkdir -p /app/journal /app/lames /app/poids \
    && chown -R pathos:pathos /app
USER pathos

# Le serveur ecoute sur toutes les interfaces DU CONTENEUR, ce qui est sans effet tant
# que la publication de port reste liee a la boucle locale de l'hote. Voir
# docker-compose.yml : `127.0.0.1:8000:8000`, et non `8000:8000`.
ENV PATHOS_HOTE=0.0.0.0 \
    PATHOS_PORT=8000 \
    PYTHONUNBUFFERED=1

EXPOSE 8000

# Le controle de sante interroge l'etat du modele, pas seulement la presence du
# serveur : un conteneur qui repond sans modele charge n'est pas en bonne sante.
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request, json, sys; \
d = json.load(urllib.request.urlopen('http://127.0.0.1:8000/api/etat', timeout=4)); \
sys.exit(0 if d['modele']['charge'] else 1)"

ENTRYPOINT ["python", "-m", "pathos.serveur"]
CMD ["--lames", "/app/lames", "--hote", "0.0.0.0", "--port", "8000"]
