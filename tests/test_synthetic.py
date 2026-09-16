"""Pipeline v2 complet sur une lame synthétique, en CPU, en moins de dix minutes.

La lame est un TIFF pyramidal de 2 000 x 2 000 px à 0,5 µm par pixel, avec deux zones de
tissu et une zone tumorale plus sombre. Le pipeline est enchaîné avec l'encodeur factice
de 1 024 dimensions et l'ABMIL verrouillé (si ses poids sont présents), puis relancé pour
vérifier l'idempotence, puis lancé avec l'encodeur factice de 1 536 dimensions pour
vérifier le refus de dimension.

Lancer :  py -3.12 -m pytest tests/test_synthetic.py -q
"""
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

RACINE = Path(__file__).resolve().parents[1]
SRC = RACINE / "src"
sys.path.insert(0, str(SRC))

from pathos import ingest, patch, predict, report, tissue, extract   # noqa: E402
from pathos.state import Etat, executer_etape                       # noqa: E402
from pathos.store import StoreLame, slug_patches, stores_du_dossier  # noqa: E402


def ecrire_lame_synthetique(chemin: Path, cote: int = 2000, mpp: float = 0.5) -> Path:
    import tifffile
    rng = np.random.default_rng(0)
    image = np.full((cote, cote, 3), 245, np.uint8)
    yy, xx = np.mgrid[0:cote, 0:cote]
    tissu = ((xx - 700) ** 2 + (yy - 900) ** 2 < 500 ** 2) | ((xx - 1400) ** 2 / 1.5 + (yy - 600) ** 2 < 300 ** 2)
    image[tissu] = rng.normal([200, 150, 190], 12, size=(int(tissu.sum()), 3)).clip(0, 255).astype(np.uint8)
    tumeur = (xx - 700) ** 2 + (yy - 900) ** 2 < 150 ** 2
    image[tumeur] = rng.normal([120, 60, 140], 10, size=(int(tumeur.sum()), 3)).clip(0, 255).astype(np.uint8)
    with tifffile.TiffWriter(chemin) as tif:
        niveau = image
        for i in range(4):
            tif.write(niveau, tile=(256, 256), photometric="rgb", compression="jpeg",
                      resolution=(1e4 / (mpp * 2 ** i), 1e4 / (mpp * 2 ** i)), resolutionunit="CENTIMETER",
                      subfiletype=0 if i == 0 else 1, metadata=None)
            niveau = niveau[::2, ::2]
    return chemin


@pytest.fixture(scope="module")
def dossier(tmp_path_factory):
    base = tmp_path_factory.mktemp("pathos_v2")
    lames = base / "lames"
    lames.mkdir()
    ecrire_lame_synthetique(lames / "synthetique_A.tif")
    ecrire_lame_synthetique(lames / "synthetique_B.tif", cote=1600)
    return base


def test_pipeline_complet_cpu(dossier):
    depart = time.time()
    lames, job = dossier / "lames", dossier / "job"
    slug = slug_patches(0.5, 224)
    temps = {}

    # ingest
    config = ingest.config_ingest(None)
    for chemin in ingest.recenser_lames(lames):
        store = StoreLame.creer(job, chemin)
        c = executer_etape(store, "ingest", config, lambda s, cfg, p=chemin: ingest.ingerer(s, cfg, p), dossier_travail=job)
        assert c["statut"] == "completed", c
        temps["ingest"] = c["duree_s"]
    stores = stores_du_dossier(job)
    assert len(stores) == 2
    attrs = stores[0].attrs()
    assert attrs["mpp"] == 0.5 and attrs["largeur"] == 2000 and attrs["niveaux"] >= 1
    assert (stores[0].chemin / "thumbnails" / "slide.png").exists()

    # tissue
    for store in stores:
        c = executer_etape(store, "tissue", tissue.config_tissue(), tissue.segmenter, dossier_travail=job)
        assert c["statut"] == "completed", c
        temps["tissue"] = c["duree_s"]
    couverture = stores[0].attrs("tissue")["couverture"]
    assert 0.15 < couverture < 0.45, couverture          # deux disques de tissu, pas tout, pas rien
    assert (stores[0].chemin / "tissue" / "tissue.geojson").exists()

    # patch
    for store in stores:
        c = executer_etape(store, "patch", patch.config_patch(0.5, 224, None, 0.5), patch.decouper, dossier_travail=job)
        assert c["statut"] == "completed", c
        temps["patch"] = c["duree_s"]
    n = stores[0].attrs(f"patches/{slug}")["n_patches"]
    assert 15 < n < 120, n
    coords = stores[0].lire_tableau(f"patches/{slug}", "coords")
    assert coords.shape == (n, 2) and coords.min() >= 0

    # extract avec l'encodeur factice 1024 (l'ABMIL verrouillé attend 1024)
    for store in stores:
        c = executer_etape(store, "extract", extract.config_extract("fake1024", slug, 16, "fp16"),
                           lambda s, cfg: extract.extraire(s, cfg, "cpu"), device="cpu", dossier_travail=job)
        assert c["statut"] == "completed", c
        temps["extract"] = c["duree_s"]
    features = stores[0].lire_tableau(f"features/{slug}/fake1024", "features")
    assert features.shape == (n, 1024) and features.dtype == np.float16
    assert stores[0].attrs(f"features/{slug}/fake1024")["precision"] == "fp32"    # fp16 refusé sur CPU

    # predict avec l'ABMIL verrouillé si présent, sinon on le dit
    poids = [p for p in predict.MODELES["abmil_uni_v1"]["poids"] if p.exists()]
    if not poids:
        pytest.skip("poids ABMIL verrouillés absents de ce poste")
    for store in stores:
        c = executer_etape(store, "predict", predict.config_predict("abmil_uni_v1", "fake1024", slug, 5),
                           lambda s, cfg: predict.predire(s, cfg, "cpu"), device="cpu", dossier_travail=job)
        assert c["statut"] == "completed", c
        temps["predict"] = c["duree_s"]
    prediction = stores[0].lire_json(f"predict/{slug}/fake1024/abmil_uni_v1/prediction.json")
    assert 0.0 <= prediction["score"] <= 1.0
    assert prediction["modele"]["parametres"] == 361346
    assert prediction["mc"]["passes"] == 5
    assert prediction["foyer_principal"]["diametre_mm"] is not None

    # report
    for store in stores:
        c = executer_etape(store, "report", report.config_report(slug, "fake1024", "abmil_uni_v1"), report.rapporter, dossier_travail=job)
        assert c["statut"] == "completed", c
        temps["report"] = c["duree_s"]
    assert (stores[0].chemin / "summary.png").exists() and (stores[0].chemin / "report.json").exists()
    chemin_cohorte = report.cohorte_csv(job, stores)
    with open(chemin_cohorte, newline="", encoding="utf-8") as flux:
        assert len(list(csv.DictReader(flux))) == 2

    # idempotence : relancer ne refait rien
    c = executer_etape(stores[0], "patch", patch.config_patch(0.5, 224, None, 0.5), patch.decouper, dossier_travail=job)
    assert c["statut"] == "skipped", c
    # configuration différente : refait, et l'aval devient périmé
    c = executer_etape(stores[0], "patch", patch.config_patch(0.5, 224, None, 0.3), patch.decouper, dossier_travail=job)
    assert c["statut"] == "completed"
    assert Etat(stores[0]).statut("extract") == "stale"

    # dimension incompatible refusée avant tout calcul
    with pytest.raises(ValueError):
        predict.config_predict("abmil_uni_v1", "fake1536", slug)

    print("temps par étape (s) :", temps)
    assert time.time() - depart < 600


def test_verrou_vivant_fait_sauter_la_lame(dossier):
    from pathos.state import Verrou, EtapeVerrouillee
    job = dossier / "job"
    store = stores_du_dossier(job)[0]
    with Verrou(store, "tissue"):
        c = executer_etape(store, "tissue", tissue.config_tissue(), tissue.segmenter, force=True, dossier_travail=job)
    assert c["statut"] == "locked"
    assert not (store.chemin / "tissue.lock").exists()


def test_status_ne_plante_pas_sur_un_state_illisible(dossier):
    job = dossier / "job"
    store = stores_du_dossier(job)[1]
    (store.chemin / "state.json").write_text("{ pas du json", encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(SRC), "PYTHONIOENCODING": "utf-8"}
    # Depuis src/ : à la racine du dépôt, l'ancien paquet pathos/ masquerait src/pathos.
    sortie = subprocess.run([sys.executable, "-m", "pathos.cli", "status", "--job-dir", str(job)],
                            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, cwd=str(SRC))
    assert sortie.returncode == 0, sortie.stderr
    assert "illisible" in sortie.stdout
