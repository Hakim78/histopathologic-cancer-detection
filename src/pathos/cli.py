"""Ligne de commande de Pathos Pro v2 : une sous-commande par étape, reprise idempotente.

    pathos ingest --wsi-dir D --job-dir J
    pathos tissue --job-dir J
    pathos patch --job-dir J --mpp 0.5 --size 224
    pathos extract --job-dir J --encoder hoptimus0
    pathos predict --job-dir J --encoder hoptimus0 --model abmil_hoptimus0
    pathos report --job-dir J
    pathos benchmark --job-dir J --labels labels.csv --out resultats.csv
    pathos status --job-dir J
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from . import benchmark as benchmark_module
from . import device as device_module
from . import extract as extract_module
from . import ingest as ingest_module
from . import patch as patch_module
from . import predict as predict_module
from . import report as report_module
from . import tissue as tissue_module
from .state import ETAPES, Etat, executer_etape, nettoyer_verrous_morts
from .store import StoreLame, slug_patches, stores_du_dossier

app = typer.Typer(help="Pathos Pro v2 : pipeline de lame entière, reprenable et inspectable.", no_args_is_help=True)
console = Console()
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s : %(message)s")

OptionJob = typer.Option(..., "--job-dir", help="Dossier de travail, un store .zarr par lame.")
OptionForce = typer.Option(False, "--force", help="Refaire l'étape même si elle est déjà faite.")
OptionSlide = typer.Option(None, "--slide", help="Ne traiter que les lames dont le nom contient ce texte (ou motif *).")
OptionDevice = typer.Option("auto", "--device", help="auto, cpu, cuda, cuda:N ou mps.")
OptionGpu = typer.Option(None, "--gpu", help="Raccourci de --device cuda:N.")


def _stores(job_dir: Path, slide: Optional[str]) -> list[StoreLame]:
    retires = nettoyer_verrous_morts(job_dir)
    if retires:
        console.print(f"[yellow]{len(retires)} verrou(s) mort(s) retiré(s) : {', '.join(retires[:5])}[/]")
    stores = stores_du_dossier(job_dir, slide)
    if not stores:
        console.print(f"[red]Aucun store dans {job_dir}. Lancer d'abord : pathos ingest --wsi-dir ... --job-dir {job_dir}[/]")
        raise typer.Exit(code=2)
    return stores


def _bilan(nom: str, comptes: list[dict]) -> None:
    table = Table(title=f"pathos {nom}")
    for colonne in ("lame", "statut", "durée (s)", "motif"):
        table.add_column(colonne)
    for c in comptes:
        couleur = {"completed": "green", "skipped": "blue", "failed": "red", "locked": "yellow"}.get(c["statut"], "white")
        table.add_row(c["lame"], f"[{couleur}]{c['statut']}[/]", f"{c['duree_s']:.1f}", str(c.get("motif", ""))[:90])
    console.print(table)
    echecs = sum(c["statut"] == "failed" for c in comptes)
    console.print(f"{sum(c['statut'] == 'completed' for c in comptes)} faite(s), "
                  f"{sum(c['statut'] == 'skipped' for c in comptes)} sautée(s), {echecs} en échec, "
                  f"{sum(c['statut'] == 'locked' for c in comptes)} verrouillée(s) ailleurs.")
    if echecs:
        raise typer.Exit(code=1)


@app.command()
def ingest(wsi_dir: Path = typer.Option(..., "--wsi-dir", help="Dossier des lames de scanner."),
           job_dir: Path = OptionJob, mpp: Optional[float] = typer.Option(None, "--mpp", help="Échelle imposée aux lames sans mpp."),
           force: bool = OptionForce, slide: Optional[str] = OptionSlide):
    """Recense les lames, crée un store par lame, lit l'échelle, écrit la vignette."""
    lames = ingest_module.recenser_lames(wsi_dir)
    if slide:
        lames = [l for l in lames if slide in l.name]
    if not lames:
        console.print(f"[red]Aucune lame reconnue dans {wsi_dir}[/]")
        raise typer.Exit(code=2)
    job_dir.mkdir(parents=True, exist_ok=True)
    nettoyer_verrous_morts(job_dir)
    config = ingest_module.config_ingest(mpp)
    comptes = []
    for chemin in lames:
        store = StoreLame.creer(job_dir, chemin)
        comptes.append(executer_etape(store, "ingest", config, lambda s, c, p=chemin: ingest_module.ingerer(s, c, p),
                                      force=force, dossier_travail=job_dir))
    _bilan("ingest", comptes)


@app.command()
def tissue(job_dir: Path = OptionJob, force: bool = OptionForce, slide: Optional[str] = OptionSlide,
           min_area_um2: float = typer.Option(20000.0, "--min-area-um2"), closing_um: float = typer.Option(50.0, "--closing-um")):
    """Masque tissulaire par Otsu sur la luminance, GeoJSON, PNG, superposition."""
    config = tissue_module.config_tissue(aire_min_um2=min_area_um2, fermeture_um=closing_um)
    comptes = [executer_etape(s, "tissue", config, tissue_module.segmenter, force=force, dossier_travail=job_dir)
               for s in _stores(job_dir, slide)]
    _bilan("tissue", comptes)


@app.command()
def patch(job_dir: Path = OptionJob, mpp: float = typer.Option(0.5, "--mpp", help="Résolution cible en µm par pixel."),
          size: int = typer.Option(224, "--size"), stride: Optional[int] = typer.Option(None, "--stride"),
          min_tissue: float = typer.Option(0.5, "--min-tissue"), force: bool = OptionForce, slide: Optional[str] = OptionSlide):
    """Grille de patches à la résolution cible, fraction de tissu par patch."""
    config = patch_module.config_patch(mpp, size, stride, min_tissue)
    comptes = [executer_etape(s, "patch", config, patch_module.decouper, force=force, dossier_travail=job_dir)
               for s in _stores(job_dir, slide)]
    _bilan("patch", comptes)


@app.command()
def extract(job_dir: Path = OptionJob, encoder: str = typer.Option("hoptimus0", "--encoder"),
            mpp: float = typer.Option(0.5, "--mpp"), size: int = typer.Option(224, "--size"),
            batch_size: int = typer.Option(32, "--batch-size"), precision: str = typer.Option("fp16", "--precision"),
            no_normalize: bool = typer.Option(False, "--no-normalize", help="Sans normalisation de Macenko."),
            device: str = OptionDevice, gpu: Optional[int] = OptionGpu, force: bool = OptionForce, slide: Optional[str] = OptionSlide):
    """Features par patch, une fois pour toutes, réutilisées par predict."""
    dev = device_module.resoudre(device, gpu)
    config = extract_module.config_extract(encoder, slug_patches(mpp, size), batch_size, precision, not no_normalize)
    console.print(f"device : {dev}, précision : {device_module.precision_effective(precision, dev)}")
    comptes = [executer_etape(s, "extract", config, lambda st, c: extract_module.extraire(st, c, dev), force=force,
                              device=dev, dossier_travail=job_dir) for s in _stores(job_dir, slide)]
    _bilan("extract", comptes)


@app.command()
def predict(job_dir: Path = OptionJob, encoder: str = typer.Option("hoptimus0", "--encoder"),
            model: str = typer.Option("abmil_hoptimus0", "--model"), mpp: float = typer.Option(0.5, "--mpp"),
            size: int = typer.Option(224, "--size"), mc_passes: int = typer.Option(20, "--mc-passes"),
            device: str = OptionDevice, gpu: Optional[int] = OptionGpu, force: bool = OptionForce, slide: Optional[str] = OptionSlide):
    """Score de lame, décision au seuil verrouillé, MC Dropout, attention, plus grand foyer en mm."""
    dev = device_module.resoudre(device, gpu)
    try:
        config = predict_module.config_predict(model, encoder, slug_patches(mpp, size), mc_passes)
    except ValueError as erreur:
        console.print(f"[red]{erreur}[/]")
        raise typer.Exit(code=2)
    comptes = [executer_etape(s, "predict", config, lambda st, c: predict_module.predire(st, c, dev), force=force,
                              device=dev, dossier_travail=job_dir) for s in _stores(job_dir, slide)]
    _bilan("predict", comptes)


@app.command()
def report(job_dir: Path = OptionJob, encoder: str = typer.Option("hoptimus0", "--encoder"),
           model: str = typer.Option("abmil_hoptimus0", "--model"), mpp: float = typer.Option(0.5, "--mpp"),
           size: int = typer.Option(224, "--size"), force: bool = OptionForce, slide: Optional[str] = OptionSlide):
    """report.json et summary.png par lame, cohort.csv pour le dossier."""
    config = report_module.config_report(slug_patches(mpp, size), encoder, model)
    stores = _stores(job_dir, slide)
    comptes = [executer_etape(s, "report", config, report_module.rapporter, force=force, dossier_travail=job_dir) for s in stores]
    chemin = report_module.cohorte_csv(job_dir, stores)
    console.print(f"cohorte : {chemin}")
    _bilan("report", comptes)


@app.command()
def benchmark(job_dir: Path = OptionJob, labels: Path = typer.Option(..., "--labels", help="CSV : nom de lame, label 0/1."),
              out: Path = typer.Option(..., "--out", help="CSV de sortie ; un JSON du même nom est écrit à côté."),
              encoder: str = typer.Option("hoptimus0", "--encoder"), model: str = typer.Option("abmil_hoptimus0", "--model"),
              mpp: float = typer.Option(0.5, "--mpp"), size: int = typer.Option(224, "--size")):
    """AUC avec IC bootstrap, sensibilité et spécificité au seuil verrouillé, temps par lame."""
    stores = _stores(job_dir, None)
    resultat = benchmark_module.benchmark(job_dir, stores, benchmark_module.lire_labels(labels), out, model, encoder, slug_patches(mpp, size))
    console.print_json(data=resultat)


@app.command()
def status(job_dir: Path = OptionJob):
    """Tableau lames x étapes, lu depuis chaque state.json, sans jamais planter."""
    retires = nettoyer_verrous_morts(job_dir)
    stores = stores_du_dossier(job_dir)
    table = Table(title=f"pathos status  {job_dir}")
    table.add_column("lame")
    for etape in ETAPES:
        table.add_column(etape, justify="center")
    glyphes = {"completed": "[green]✓[/]", "running": "[yellow]…[/]", "failed": "[red]✗[/]", "stale": "[magenta]~[/]", "pending": "[dim]·[/]"}
    comptes = {s: 0 for s in glyphes}
    for store in stores:
        etat = Etat(store)
        cellules = []
        for etape in ETAPES:
            e = etat.etape(etape)
            statut = e.get("statut", "pending")
            if (store.chemin / f"{etape}.lock").exists():
                statut = "running"
            comptes[statut] = comptes.get(statut, 0) + 1
            duree = f" {e['duree_s']:.0f}s" if e.get("duree_s") else ""
            cellules.append(f"{glyphes.get(statut, statut)}{duree}")
        nom = store.nom + (" [red](state.json illisible)[/]" if etat.illisible else "")
        table.add_row(nom, *cellules)
    console.print(table)
    console.print(f"{len(stores)} lame(s) ; étapes faites {comptes['completed']}, en échec {comptes['failed']}, "
                  f"périmées {comptes['stale']}, en cours {comptes['running']} ; verrous morts retirés : {len(retires)}.")
    console.print("légende : ✓ faite, … en cours, ✗ échec, ~ périmée (amont refait), · à faire")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    app()


if __name__ == "__main__":
    main()
