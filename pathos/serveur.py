"""
Serveur local : sert l'interface et expose le noyau.

Tout tourne sur la machine. Aucune donnee ne quitte le poste, ce qui repond a
l'article L.1111-8 du code de la sante publique : sans hebergement pour le compte d'un
tiers, l'obligation HDS ne s'applique pas.

Le serveur n'ecoute que sur la boucle locale par defaut. Ouvrir sur le reseau d'un
etablissement demande une decision explicite, et changerait la nature du traitement.

Usage :  py -3.12 -m pathos.serveur [--lames DOSSIER] [--port 8000]
"""
import argparse
import getpass
import hashlib
import io
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException                          # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles                         # noqa: E402
from PIL import Image                                               # noqa: E402
from pydantic import BaseModel                                      # noqa: E402

from pathos import (DESTINATION_USAGE, __version__, annotations,  # noqa: E402
                    balayage, cas, coloration, compte_rendu, configuration, gradcam,
                    file_calcul, inference, journal, lame, lame_entiere, modele,
                    similarite, surveillance, tuilage)

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web')

application = FastAPI(title='Pathos Pro', version=__version__)

# Etat du serveur. Le modele est charge une seule fois : 0,5 s a chaque requete serait
# insupportable, et rien ne justifie de le recharger.
etat = {
    'dossier_lames': None,
    'dossier_lancement': None,  # dossier passe en ligne de commande, avant le profil
    'surveillance': None,   # arrivee des lames dans le dossier de travail
    'ouvertes': {},         # lames ouvertes a la main : nom -> {chemin, ouverte_le, par}
    'hote': '127.0.0.1',    # adresse d'ecoute : le parcours des disques exige le poste local
    'acces': {},            # nom -> instant du dernier acces a la source ouverte
    'modele': None,
    'infos_modele': None,
    'empreinte': None,
    'journal': None,
    'sources': {},          # nom -> SourceLame ouverte
    'analyses': {},         # nom -> resultat de la derniere analyse
    'index': {},            # nom -> Index de similarite de la lame
    'verdict_lame': None,   # reseau ABMIL, ou None s'il n'a pas pu etre charge
    'file_calcul': file_calcul.FileCalcul(),   # representations H-optimus-0 calculees a l'arrivee
    'progression': None,    # avancement de l'analyse en cours, lu sans verrou
    'operateur': None,      # praticien declare a l'ouverture de session
    'profil': None,         # profil du laboratoire : calibration locale
    'annotations': None,    # registre des marques du praticien
    'verrou': threading.Lock(),
}


ETAPES = {
    'attente': "Mise en file",
    'tuilage': "Repérage du tissu",
    'coloration': "Calibration de la coloration",
    'reperage': "Repérage sur toute la lame",
    'examen': "Examen des zones signalées",
    'inference': "Lecture des tuiles",
    'journal': "Écriture au journal",
    'termine': "Termine",
    'echec': "Interrompu",
}


def _avancer(etape, courant=0, total=0, lame=None):
    """Publie l'avancement de l'analyse en cours.

    Une analyse de plusieurs minutes qui n'affiche rien est indiscernable d'un
    blocage. L'operateur relance, et deux analyses partent sur la meme lame.
    L'ecriture est un remplacement de dictionnaire, donc atomique du point de vue
    d'un lecteur : la route de lecture n'a pas besoin du verrou, qui est justement
    tenu par l'analyse pendant tout ce temps.
    """
    courante = etat['progression'] or {}
    etat['progression'] = {
        'lame': lame or courante.get('lame'),
        'etape': etape,
        'courant': courant,
        'total': total,
        'debut': courante.get('debut') or time.time(),
    }


# Limites du systeme, chacune avec sa source. Elles sont servies par l'API pour etre
# affichees a l'écran, et non releguees dans une documentation que personne n'ouvre.
# Une performance sans son domaine de validite se lit comme une performance universelle.
LIMITES = [
    {
        'titre': "Valide sur ganglion sentinelle, pas sur curage axillaire",
        'detail': ("Un même modèle passe d'un FROC de 0,838 sur CAMELYON16 à 0,744 sur "
                   "des ganglions sentinelles réels, puis a 0,503 sur des curages "
                   "axillaires, pendant que l'AUC de lame ne perd que 4 à 7 points. Sur "
                   "les curages, 9 088 fausses alertes ont été relevées sur 259 lames "
                   "negatives, soit environ 35 par lame, dues à des remaniements "
                   "post-opératoires absents du jeu d'entraînement."),
        'source': 'Jarkman et al., Cancers 2022;14(21):5424',
        'portee': 'domaine',
    },
    {
        'titre': "Les cellules tumorales isolées sont mal détectées",
        'detail': ("Le seul essai prospectif publié sur ganglion sentinelle mammaire "
                   "donne, pour l'algorithme seul, 100 % de détection sur les "
                   "macrométastases, 95,8 % sur les micrométastases, et 44,4 % sur les "
                   "cellules tumorales isolées. Sur CAMELYON17, tous les participants "
                   "restaient sous 40 % sur cette classe. A retenir : l'accord entre "
                   "pathologistes experts sur cette même classe n'est que de kappa 0,39 "
                   "a 0,62, et une cellule tumorale isolée classe pN0(i+), sans "
                   "consequence thérapeutique documentée."),
        'source': ("van Dooijeweert et al., Nature Cancer 2024;5:1195-1205 ; "
                   "Cserni et al., EWGBSP"),
        'portee': 'sensibilite',
    },
    {
        'titre': "La performance publiée est auto-déclarée",
        'detail': ("Les étiquettes du jeu de test de CAMELYON16 sont publiquement "
                   "téléchargeables et le classement officiel est ferme depuis novembre "
                   "2016. Aucune vérification indépendante n'est possible, ni pour ce "
                   "modèle ni pour aucun de ceux publies depuis. Sur un protocole "
                   "d'évaluation unique, onze modèles de fondation sur seize dépassent "
                   "0,98 sur ce jeu et deux atteignent 1,000 : il ne discrimine plus."),
        'source': 'Ehteshami Bejnordi et al., JAMA 2017;318(22):2199-2210',
        'portee': 'evaluation',
    },
    {
        'titre': "L'assistance n'est pas la somme des performances",
        'detail': ("Quand le modèle a raison, l'assistance améliore la performance du "
                   "lecteur (rapport de côtés 4,289). Quand il a tort, elle la dégradé "
                   "(rapport de côtés 0,253). Dans l'essai CONFIDENT-B, le pathologiste "
                   "assisté fait moins bien que l'algorithme seul sur les "
                   "micrométastases, 80,0 % contre 95,8 %. C'est pourquoi cet outil "
                   "signalé son incertitude au lieu de trancher systématiquement."),
        'source': ('Kiani et al., npj Digital Medicine 2020;3:23 ; '
                   'van Dooijeweert et al., Nature Cancer 2024'),
        'portee': 'usage',
    },
    {
        'titre': "Les lecteurs de formats de scanner ne sont garantis par aucun fabricant",
        'detail': ("Les fichiers Aperio, Hamamatsu, 3DHISTECH, Leica, Roche Ventana et "
                   "les TIFF exportés par Philips sont lus par OpenSlide, une "
                   "bibliothèque libre dont les lecteurs sont issus de rétro-ingénierie : "
                   "aucun fabricant ne les fournit ni ne les valide. Le DICOM WSI "
                   "(supplément 145) est lu par la même bibliothèque depuis sa version "
                   "4.0. Les fichiers Ventana BIF ne sont lus que si leur direction de "
                   "jonction est RIGHT ou UP : une lame DP 200 publique en direction "
                   "LEFT est refusée par OpenSlide 4.0.1 (issues 234 et 759, ouvertes). "
                   "Le format Philips iSyntax n'est pas lu par OpenSlide : il passe "
                   "par libisyntax, elle aussi issue de rétro-ingénierie, ou par une "
                   "conversion en DICOM avec le logiciel du fabricant. Une lame que le "
                   "lecteur ouvre mal se manifeste par un échec d'ouverture ou une "
                   "échelle refusée ; un écart de rendu colorimétrique avec la "
                   "visionneuse du fabricant, lui, n'est pas détecté. Aucun de ces "
                   "lecteurs n'a été validé sur les lames d'un laboratoire "
                   "partenaire."),
        'source': ('openslide.org, formats pris en charge, version 4.0.1 ; '
                   'github.com/openslide/openslide issues 234 et 759 ; '
                   'DICOM PS3.3 supplément 145 ; libisyntax, dépôt public'),
        'portee': 'lecture',
    },
]


# Un ecart-type de 0,0142 ne dit rien a un praticien. Une phrase, si. Le principe est
# repris de nuclei.io (etude de lecture de Stanford), qui remplace ses seuils numeriques
# par un vocabulaire (« I swear », « Very confident », « Likely ») et montre sous
# chaque etiquette les objets concernes.
#
# Les bornes ne sont pas inventees : 0,05 et 0,95 sont celles hors desquelles ce modele
# ne mesure pas l'incertitude, faute qu'elle soit exploitable.
BANDES_CONFIANCE = [
    (0.9999, 'certain', "Le modèle en jurerait"),
    (0.999, 'tres_confiant', "Tres confiant"),
    (0.99, 'confiant', "Confiant"),
    (0.95, 'probable', "Probablement positif"),
    (0.50, 'penche_positif', "Penche vers positif"),
    (0.05, 'indecis', "Indécis"),
    (0.00, 'penche_negatif', "Penche vers négatif"),
]


def _bande_confiance(probabilite):
    """Traduit une probabilite en une phrase que le praticien peut utiliser."""
    for seuil, cle, libelle in BANDES_CONFIANCE:
        if probabilite >= seuil:
            return {'cle': cle, 'libelle': libelle}
    return {'cle': 'penche_negatif', 'libelle': "Penche vers négatif"}


# --------------------------------------------------------------------------------------
# Modeles de requete
# --------------------------------------------------------------------------------------

class RequeteAnalyse(BaseModel):
    lame: str
    cote: int = 96
    pas: int = 192
    maximum: int = 300
    tta: bool = True
    incertitude: bool = True
    # Deux passes par defaut : sur une vraie lame, l'exhaustif demande des heures.
    deux_passes: bool = True
    # Relancer un calcul complet meme si l'analyse de la lame est deja en memoire.
    forcer: bool = False
    # Impression du praticien declaree avant l'assistance, journalisee avec l'analyse :
    # c'est elle qui autorise le copilote a commenter le resultat.
    impression: str | None = None


class RequeteSession(BaseModel):
    operateur: str
    fonction: str = ''


class RequeteProfil(BaseModel):
    laboratoire: str = ''
    site: str = ''
    scanner: str = ''
    coloration: str = 'H&E'
    dossier_surveille: str = ''
    calibrable: dict = {}


class RequeteAnnotation(BaseModel):
    lame: str
    type: str
    geometrie: dict
    texte: str | None = None
    mesure_um: float | None = None


class RequeteDecision(BaseModel):
    lame: str
    issue: str
    commentaire: str = ''
    assistance_active: bool = True
    duree_lecture_s: float | None = None


# --------------------------------------------------------------------------------------
# Utilitaires
# --------------------------------------------------------------------------------------

def _chemin_lame(nom):
    """Chemin d'une lame : dans le dossier de travail, ou ouverte a la main."""
    if nom.startswith(PREFIXE_OUVERTE):
        entree = etat['ouvertes'].get(nom[len(PREFIXE_OUVERTE):])
        if entree is None:
            raise HTTPException(404, f"Lame « {nom} » retirée de la liste")
        return entree['chemin']
    return os.path.join(etat['dossier_lames'], nom)


# Sources gardees ouvertes en meme temps. Chaque lame ouverte par OpenSlide garde un
# descripteur de fichier et un cache de tuiles : une liste de travail de cent lames ne
# doit pas en tenir cent ouvertes pour toujours. Les moins recemment utilisees sont
# fermees ; elles se rouvrent a la demande, en quelques dizaines de millisecondes.
MAX_SOURCES_OUVERTES = 16
# Une source touchee depuis moins de ce delai peut encore servir une requete en vol :
# on ne la ferme pas sous les pieds d'un autre fil.
DELAI_EVICTION_S = 5.0
_verrou_sources = threading.Lock()


def _lame_en_analyse():
    """Nom de la lame en cours d'analyse, ou None."""
    if not etat['verrou'].locked():
        return None
    return (etat['progression'] or {}).get('lame')


def _evincer_sources():
    """Ferme les sources les moins recemment utilisees au-dela du plafond. Sous verrou."""
    protegee = _lame_en_analyse()
    maintenant = time.time()
    while len(etat['sources']) > MAX_SOURCES_OUVERTES:
        candidats = sorted(etat['sources'], key=lambda n: etat['acces'].get(n, 0))
        for candidat in candidats:
            if candidat == protegee:
                continue
            if maintenant - etat['acces'].get(candidat, 0) < DELAI_EVICTION_S:
                continue
            source = etat['sources'].pop(candidat)
            etat['acces'].pop(candidat, None)
            try:
                source.fermer()
            except Exception:
                pass
            break
        else:
            return          # tout est protege ou trop recent : on garde


def _source(nom):
    """Ouvre la lame si besoin et la garde ouverte. Une lame native coute cher a ouvrir."""
    with _verrou_sources:
        source = etat['sources'].get(nom)
        if source is not None:
            etat['acces'][nom] = time.time()
            return source
    chemin = _chemin_lame(nom)
    if not os.path.exists(chemin):
        if nom.startswith(PREFIXE_OUVERTE):
            raise HTTPException(404, f"Fichier introuvable : {chemin}. Le disque ou la "
                                     "clé qui le porte est-il branché ?")
        raise HTTPException(404, f"Lame « {nom} » introuvable")
    try:
        source = lame.ouvrir(chemin)
    except lame.SourceIntrouvable as erreur:
        raise HTTPException(400, str(erreur))
    with _verrou_sources:
        deja = etat['sources'].get(nom)
        if deja is not None:
            # Deux requetes ont ouvert la meme lame en parallele : une seule reste.
            try:
                source.fermer()
            except Exception:
                pass
            etat['acces'][nom] = time.time()
            return deja
        etat['sources'][nom] = source
        etat['acces'][nom] = time.time()
        _evincer_sources()
    return source


def _fermer_source(nom):
    """Ferme et oublie une source, si elle est ouverte. Sous verrou."""
    with _verrou_sources:
        source = etat['sources'].pop(nom, None)
        etat['acces'].pop(nom, None)
    if source is not None:
        try:
            source.fermer()
        except Exception:
            pass


def _ecrire_json_atomique(chemin, donnees):
    """Ecrit un JSON en entier ou pas du tout : un arret pendant l'ecriture ne doit pas
    laisser un registre a moitie ecrit, illisible au prochain demarrage."""
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    temporaire = f"{chemin}.{os.getpid()}.tmp"
    with open(temporaire, 'w', encoding='utf-8') as flux:
        json.dump(donnees, flux, ensure_ascii=False, indent=2)
        flux.flush()
        os.fsync(flux.fileno())
    os.replace(temporaire, chemin)


def _png(tableau):
    tampon = io.BytesIO()
    Image.fromarray(tableau).save(tampon, format='PNG')
    return Response(tampon.getvalue(), media_type='image/png')


# Cote des patchs d'entrainement. Fixe par le modele, affiche comme non modifiable dans
# le profil de laboratoire (configuration.CALIBRABLE['cote_tuile']).
COTE_MODELE = 96


def _tuile_modele(source, x, y, cote):
    """Tuile lue comme le modele doit la voir.

    `cote` est le cote au niveau 0 tel que l'analyse l'a produit. Le facteur de lecture
    s'en deduit par rapport au cote du modele : une analyse ancienne, faite a 96 px au
    niveau 0, est relue telle quelle ; une analyse au grossissement d'entrainement, faite
    a 384 px, est ramenee a 96. Deviner le facteur depuis l'echelle de la lame serait
    faux pour les analyses anterieures a ce mecanisme.
    """
    facteur = max(1, cote // COTE_MODELE)
    return tuilage.lire(source, tuilage.Tuile(x=x, y=y, cote=cote, part_tissu=0.0,
                                              facteur=facteur))


# Ce que chaque categorie implique. Formulations volontairement au conditionnel :
# l'outil enonce la consequence connue d'une taille, il ne pose pas de stade. Le stade
# pN est un acte medical, et l'attribuer serait sortir de la destination d'usage.
IMPLICATIONS = {
    'cellules tumorales isolées': (
        'pN0(i+), classe ganglion négatif. Aucune consequence thérapeutique '
        'documentée : la détection de cellules tumorales isolées ne modifie pas la '
        'prise en charge.'),
    'micrometastase': (
        'pN1mi. Pas d\'indication de curage axillaire complementaire, mais le stade '
        'et l\'irradiation changent.'),
    'macrometastase': (
        'pN1a et au-delà. Un curage axillaire complémentaire peut être indique, selon '
        'les critères de la RCP.'),
}


def _conclusion(regions, source):
    """Traduit les regions en une formulation que le pathologiste sait lire.

    Un score de probabilite ne dit rien a un praticien. Ce qui decide, ce sont les
    seuils de 0,2 mm et 2 mm, et ce qu'ils impliquent. On rapporte donc la lesion la
    plus etendue, sa categorie, et la consequence connue de cette categorie.

    Sans echelle physique, on ne conclut pas : on dit pourquoi.
    """
    if not regions:
        return {
            'etat': 'aucune_region',
            'titre': 'Aucune région au-dessus du seuil',
            'detail': "Aucune tuile n'atteint 0,50. L'absence de signal n'est pas un "
                      "diagnostic : la lame reste a valider.",
            'implication': None,
        }

    if source.microns_par_pixel is None:
        refus = getattr(source, 'echelle_refusee', None)
        cause = (f"le fichier déclaré une résolution jugee non fiable. {refus}"
                 if refus else "le fichier ne porte aucune résolution physique.")
        return {
            'etat': 'echelle_inconnue',
            'titre': 'Échelle inconnue' if not refus else 'Échelle refusée',
            'detail': f"{len(regions)} région(s) détectée(s), mais {cause} "
                      "Aucune catégorie de stadification ne peut être établie : les "
                      "seuils de 0,2 mm et 2 mm sont inapplicables.",
            'implication': None,
        }

    principale = regions[0]        # deja triee par taille decroissante
    return {
        'etat': 'mesuree',
        'titre': f"{principale['taille_mm']:.2f} mm".replace('.', ','),
        'categorie': principale['categorie'],
        'detail': (f"Lésion la plus étendue sur {len(regions)} région(s). "
                   f"{principale['tuiles']} tuiles contigues."),
        'implication': IMPLICATIONS.get(principale['categorie']),
        'a_relire': principale['a_relire'],
    }


def _categorie(cote_px, microns_par_pixel):
    """Traduit une taille en categorie de stadification.

    C'est la seule traduction qui interesse un pathologiste : les seuils 0,2 mm et 2 mm
    decident du stade pN et de la conduite a tenir. Un score de probabilite ne dit rien.

    Sans echelle physique connue, on ne peut pas conclure, et on le dit plutot que
    d'inventer une correspondance.
    """
    if not microns_par_pixel:
        return {'taille_mm': None, 'categorie': 'échelle inconnue',
                'note': "Aucune résolution physique dans le fichier : "
                        "la taille ne peut pas être établie."}
    taille_mm = cote_px * microns_par_pixel / 1000.0
    if taille_mm <= 0.2:
        categorie = 'cellules tumorales isolées'
    elif taille_mm <= 2.0:
        categorie = 'micrometastase'
    else:
        categorie = 'macrometastase'
    return {'taille_mm': round(taille_mm, 3), 'categorie': categorie, 'note': ''}


def _regrouper(predictions, tuiles, source, seuil=0.5):
    """Regroupe les tuiles positives contigues en regions, triees par TAILLE.

    Le tri par taille et non par score est une decision de conception, pas un detail :
    « 3,1 mm, macrometastase » dit tout a un pathologiste, « 0,97 » ne lui dit rien.
    """
    positives = [(t, p) for t, p in zip(tuiles, predictions) if p.probabilite >= seuil]
    if not positives:
        return []

    cote = positives[0][0].cote

    # Le voisinage se mesure au PAS d'echantillonnage, pas au cote de la tuile. Avec un
    # pas de 192 pour un cote de 96, deux tuiles voisines ne se touchent jamais : tester
    # l'adjacence a `cote` produirait autant de regions que de tuiles, et la liste
    # deviendrait illisible : ce qui s'est effectivement produit.
    xs = sorted({t.x for t in tuiles})
    ecarts = [b - a for a, b in zip(xs, xs[1:]) if b > a]
    pas = min(ecarts) if ecarts else cote

    restantes = {(t.x, t.y): (t, p) for t, p in positives}
    regions = []

    while restantes:
        depart = next(iter(restantes))
        groupe, pile = [], [depart]
        while pile:
            cle = pile.pop()
            if cle not in restantes:
                continue
            groupe.append(restantes.pop(cle))
            x, y = cle
            # Voisinage a 8 : deux foyers en diagonale appartiennent au meme amas
            # tissulaire, et les separer surestimerait le nombre de lesions.
            for dx in (-pas, 0, pas):
                for dy in (-pas, 0, pas):
                    if dx == 0 and dy == 0:
                        continue
                    voisin = (x + dx, y + dy)
                    if voisin in restantes:
                        pile.append(voisin)

        xs = [t.x for t, _ in groupe]
        ys = [t.y for t, _ in groupe]
        largeur = max(xs) - min(xs) + cote
        hauteur = max(ys) - min(ys) + cote
        etendue = max(largeur, hauteur)
        probabilites = [p.probabilite for _, p in groupe]

        region = {
            'x': min(xs), 'y': min(ys), 'largeur': largeur, 'hauteur': hauteur,
            'tuiles': len(groupe),
            'probabilite_max': round(max(probabilites), 4),
            'probabilite_moyenne': round(sum(probabilites) / len(probabilites), 4),
            'incertitude_max': round(max(p.incertitude for _, p in groupe), 4),
            'a_relire': any(p.a_relire for _, p in groupe),
        }
        region.update(_categorie(etendue, source.microns_par_pixel))
        regions.append(region)

    # Tri par taille decroissante ; a defaut d'echelle, par nombre de tuiles.
    regions.sort(key=lambda r: (r['taille_mm'] if r['taille_mm'] is not None
                                else r['tuiles']), reverse=True)
    return regions


# --------------------------------------------------------------------------------------
# Points d'entree
# --------------------------------------------------------------------------------------

@application.get('/api/etat')
def lire_etat():
    infos = etat['infos_modele'] or {}
    return {
        'version': __version__,
        'destination_usage': DESTINATION_USAGE,
        'modele': {
            'charge': etat['modele'] is not None,
            'empreinte': etat['empreinte'],
            'parametres': infos.get('parametres_total'),
            'conformite': infos.get('coherence'),
        },
        'dossier_lames': etat['dossier_lames'],
        'journal': etat['journal'].chemin if etat['journal'] else None,
    }


@application.get('/api/lames')
def lister_lames():
    dossier = etat['dossier_lames']
    if not dossier or not os.path.isdir(dossier):
        return {'lames': []}
    entrees = []
    for nom in sorted(os.listdir(dossier)):
        chemin = os.path.join(dossier, nom)
        if os.path.isdir(chemin) or lame.est_fichier_lame(nom):
            entrees.append({
                'nom': nom,
                'type': ('lame' if lame.est_lame(chemin) else 'dossier'),
                'analysee': nom in etat['analyses'],
            })
    return {'lames': entrees}


@application.get('/api/lame/{nom:path}')
def decrire_lame(nom: str):
    source = _source(nom)
    resume = source.resume()
    resume['topographie_reelle'] = getattr(source, 'topographie_reelle', True)
    resume['metadonnees_sensibles'] = list(source.metadonnees_sensibles())
    return resume


CACHE_VIGNETTES = os.path.join(RACINE, 'journal', 'cache_vignettes')
MAX_FICHIERS_CACHE_VIGNETTES = 2000


def _cle_vignette(chemin, cote):
    """Cle de cache d'une vignette : chemin, date et taille du fichier, cote demande.

    Une lame reecrite par le scanner change de date ou de taille : sa vignette est
    recalculee. Une serie DICOM est un dossier : sa date change quand un fichier
    arrive.
    """
    try:
        st = os.stat(chemin)
    except OSError:
        return None
    brut = f"{os.path.abspath(chemin)}|{st.st_mtime_ns}|{st.st_size}|{cote}"
    return hashlib.sha1(brut.encode('utf-8')).hexdigest()


def _elaguer_cache_vignettes():
    try:
        fichiers = [os.path.join(CACHE_VIGNETTES, f) for f in os.listdir(CACHE_VIGNETTES)]
    except OSError:
        return
    if len(fichiers) <= MAX_FICHIERS_CACHE_VIGNETTES:
        return
    fichiers.sort(key=lambda f: os.path.getmtime(f))
    for fichier in fichiers[:len(fichiers) - MAX_FICHIERS_CACHE_VIGNETTES // 2]:
        try:
            os.remove(fichier)
        except OSError:
            pass


@application.get('/api/vignette/{nom:path}')
def servir_vignette(nom: str, cote: int = 1024):
    """Vignette du tissu, mise en cache sur disque.

    La liste de travail demande une vignette par lame a chaque ouverture de session :
    sans cache, chaque lame de scanner est ouverte et decodee pour cela. Le cache ne
    contient que le tissu, jamais l'etiquette ni la vue macro.
    """
    cote = max(16, min(int(cote), 2048))
    chemin = _chemin_lame(nom)
    cle = _cle_vignette(chemin, cote)
    fichier = os.path.join(CACHE_VIGNETTES, cle + '.png') if cle else None
    if fichier and os.path.exists(fichier):
        return FileResponse(fichier, media_type='image/png')
    reponse = _png(_source(nom).vignette(cote))
    if fichier:
        try:
            os.makedirs(CACHE_VIGNETTES, exist_ok=True)
            temporaire = f"{fichier}.{threading.get_ident()}.tmp"
            with open(temporaire, 'wb') as flux:
                flux.write(reponse.body)
            os.replace(temporaire, fichier)
            _elaguer_cache_vignettes()
        except OSError:
            pass                                # le cache est une commodite
    return reponse


@application.get('/api/region/{nom:path}')
def servir_region(nom: str, x: int, y: int, largeur: int, hauteur: int, sortie: int = 0):
    """Region de lame, eventuellement reechantillonnee pour l'affichage."""
    source = _source(nom)
    largeur = max(1, min(int(largeur), source.largeur))
    hauteur = max(1, min(int(hauteur), source.hauteur))
    sortie = max(0, min(int(sortie), 4096))
    # Une origine hors de la lame donne du blanc, pas une erreur ; mais un entier
    # absurde n'a pas a atteindre le lecteur.
    x = max(-largeur, min(int(x), source.largeur))
    y = max(-hauteur, min(int(y), source.hauteur))
    # Lecture au niveau de pyramide adapte a la sortie : lire une lame de scanner
    # entiere au niveau 0 pour l'afficher en 2 048 px decodait des gigapixels.
    if sortie and sortie < largeur:
        return _png(source.region_reduite(x, y, largeur, hauteur, sortie))
    if largeur * hauteur > lame.BUDGET_PIXELS:
        raise HTTPException(400, "Région trop grande pour une lecture au 1:1 : demander "
                                 "une sortie réduite (paramètre sortie).")
    return _png(source.region(x, y, largeur, hauteur))


@application.post('/api/analyser')
def analyser(requete: RequeteAnalyse):
    """Lance la chaine complete sur une lame et journalise le resultat."""
    if etat['modele'] is None:
        raise HTTPException(503, "Modèle non charge")

    memorisee = etat['analyses'].get(requete.lame)
    if requete.impression not in (None, 'negatif', 'positif', 'doute'):
        raise HTTPException(400, "Impression inconnue (negatif, positif ou doute)")
    if memorisee is not None and not requete.forcer:
        # L'analyse de cette lame est deja en memoire de session : on la restitue au
        # lieu de refaire une a deux minutes de calcul. Le garde-fou d'ancrage reste
        # entier, le client n'appelle cette route qu'apres l'impression declaree, et
        # le journal ne recoit pas de doublon.
        return dict(memorisee, restauree=True)

    source = _source(requete.lame)
    etat['progression'] = None
    _avancer('attente', lame=requete.lame)

    with etat['verrou']:
        _avancer('tuilage')
        tuiles, rapport_tuilage = tuilage.tuiler(
            source, cote=requete.cote, pas=requete.pas, maximum=requete.maximum)
        if not tuiles:
            _avancer('echec')
            raise HTTPException(422, "Aucune tuile exploitable. Rescan a demander.")

        reference, infos_coloration = None, None
        _avancer('coloration', 0, len(tuiles))
        try:
            mosaique = tuilage.mosaique_calibration(source, tuiles, nombre=200)
            he, max_c = coloration.estimer_matrice(mosaique)
            reference = (he, max_c)
            infos_coloration = {
                'methode': 'macenko',
                'estimee_sur': f'mosaique de {min(200, len(tuiles))} tuiles de cette lame',
                'ratio_he': round(coloration.qualite_ratio_he(mosaique, he), 4),
            }
        except coloration.ReferenceInstable as erreur:
            rapport_tuilage.alertes.append(f"Normalisation non appliquée : {erreur}")

        moteur = inference.MoteurLocal(etat['modele'], lot=16)
        rapport_balayage = None

        if requete.deux_passes:
            # Balayage en deux passes : reperage echantillonne de toute la lame, puis
            # examen dense des seules zones signalees. Le pas de reperage n'est pas un
            # reglage : il se deduit de l'echelle physique et de la plus petite lesion
            # qu'on s'engage a croiser.
            _avancer('reperage', 0, len(tuiles))
            tuiles, predictions, rapport_balayage = balayage.balayer(
                source, moteur, cote=requete.cote, reference=reference,
                tta=requete.tta, incertitude=requete.incertitude,
                rappel=lambda etape, faites, total: _avancer(etape, faites, total))
            rapport_tuilage.alertes.extend(rapport_balayage.alertes)
            rapport_inference = inference.RapportInference(parametres={
                'mode': 'deux_passes', 'tta': requete.tta,
                'incertitude': requete.incertitude})
            rapport_inference.tuiles = len(predictions)
            rapport_inference.a_relire = sum(1 for p in predictions if p.a_relire)
            # Sans ce compte, la piste d'audit disait « 0 mesurée » quand l'ecran en
            # affichait 65 : le journal doit refleter ce qui a ete montre.
            rapport_inference.incertitude_mesuree = sum(
                1 for p in predictions if p.incertitude_mesuree)
        else:
            # L'étape est publiée AVANT l'appel : sinon le libelle precedent reste
            # affiche jusqu'au premier rappel.
            _avancer('inference', 0, len(tuiles))
            predictions, rapport_inference = inference.analyser_lame(
                source, tuiles, moteur, reference=reference,
                tta=requete.tta, incertitude=requete.incertitude,
                lot_images=16,
                rappel=lambda faites, total: _avancer('inference', faites, total))

        # La conclusion est calculee AVANT l'ecriture : le journal garde ce qui a ete
        # montre, et le copilote peut la citer.
        regions = _regrouper(predictions, tuiles, source)
        conclusion = _conclusion(regions, source)
        _avancer('journal', len(tuiles), len(tuiles))
        analyse_id = etat['journal'].enregistrer_analyse(
            source, rapport_tuilage, rapport_inference, predictions, tuiles,
            empreinte_modele=etat['empreinte'], version_logiciel=__version__,
            coloration=infos_coloration, operateur=etat['operateur'],
            impression=requete.impression, conclusion=conclusion)

        # Index de similarite construit sur la lame analysee. Ses etiquettes sont des
        # PREDICTIONS : elles montrent la coherence interne du modele, elles ne valident
        # rien. La provenance est portee par chaque voisin et affichee a l'ecran.
        try:
            etat['index'][requete.lame] = similarite.construire_depuis_lame(
                etat['modele'], source, tuiles, predictions, requete.lame)
        except Exception:
            etat['index'].pop(requete.lame, None)

    resultat = {
        'analyse_id': analyse_id,
        'lame': requete.lame,
        'tuilage': rapport_tuilage.resume(),
        'inference': rapport_inference.resume(),
        'coloration': infos_coloration,
        'balayage': rapport_balayage.resume() if rapport_balayage else None,
        'regions': [dict(r, densite=annotations.densite_par_surface(
            1, r.get('tuiles', 1), rapport_tuilage.cote_niveau0 or requete.cote,
            source.microns_par_pixel))
            for r in regions],
        'conclusion': conclusion,
        'impression': requete.impression,
        'tuiles': [
            {'x': t.x, 'y': t.y, 'cote': t.cote,
             'p': round(p.probabilite, 4), 'sigma': round(p.incertitude, 4),
             'mesuree': p.incertitude_mesuree,
             'confiance': _bande_confiance(p.probabilite),
             'relire': p.a_relire, 'motif': p.motif_relecture}
            for t, p in zip(tuiles, predictions)
        ],
        'echelle': {'microns_par_pixel': source.microns_par_pixel,
                    'grossissement': source.grossissement},
        'decision': None,
    }
    etat['analyses'][requete.lame] = resultat
    _avancer('termine', len(tuiles), len(tuiles))
    return resultat


@application.get('/api/progression')
def lire_progression():
    """Avancement de l'analyse en cours, avec estimation du temps restant.

    Route deliberement legere et sans verrou : elle doit repondre PENDANT que
    l'analyse tient le verrou, sinon elle ne sert a rien.
    """
    courante = etat['progression']
    if courante is None:
        return {'active': False}

    ecoule = time.time() - courante['debut']
    restant = None
    if courante['etape'] == 'inference' and courante['courant'] > 0:
        par_tuile = ecoule / courante['courant']
        restant = round(par_tuile * (courante['total'] - courante['courant']))

    return {
        'active': courante['etape'] not in ('termine', 'echec'),
        'lame': courante['lame'],
        'etape': courante['etape'],
        'courant': courante['courant'],
        'total': courante['total'],
        'ecoule_s': round(ecoule),
        'restant_s': restant,
        'libelle': ETAPES.get(courante['etape'], courante['etape']),
    }


@application.get('/api/similaires/{nom:path}')
def chercher_similaires(nom: str, x: int, y: int, cote: int = 96, k: int = 5):
    """Cas de la meme lame que le modele traite comme celui-ci.

    C'est la troisieme methode d'explicabilite : Grad-CAM dit ou le modele regarde,
    le Monte Carlo s'il hesite, la similarite a quoi le cas ressemble.
    """
    index = etat['index'].get(nom)
    if index is None or not len(index):
        raise HTTPException(404, "Aucune base de similarite pour cette lame. "
                                 "Lancer l'analyse d'abord.")
    source = _source(nom)
    image = _tuile_modele(source, x, y, cote)
    with etat['verrou']:
        vecteur = similarite.extraire(etat['modele'], [image])
        voisins = index.chercher(vecteur, k=k)[0]

    # On ecarte la requete si elle est elle-meme dans la base : se retrouver premier de
    # sa propre liste n'explique rien.
    voisins = [v for v in voisins if not (v['x'] == x and v['y'] == y)][:k]
    return {
        'x': x, 'y': y, 'cote': cote,
        'voisins': voisins,
        'resume': similarite.resumer_voisins(voisins),
        'moteur': index.moteur,
        'base': len(index),
        'repere_precision_rang5': 0.979,
    }


@application.get('/api/gradcam/{nom:path}')
def servir_gradcam(nom: str, x: int, y: int, cote: int = 96):
    """Carte d'attention superposee a la tuile demandee.

    Servie a la demande, tuile par tuile : calculer le Grad-CAM de toutes les tuiles a
    l'analyse couterait une passe arriere par tuile pour une information que le
    pathologiste ne consulte que sur les quelques regions qui l'interrogent.
    """
    if etat['modele'] is None:
        raise HTTPException(503, "Modèle non charge")
    source = _source(nom)
    image = _tuile_modele(source, x, y, cote)
    tenseur = inference._en_tenseur([image])
    with etat['verrou']:
        _, _, superposee = gradcam.expliquer(etat['modele'], image, tenseur,
                                             avec_contrefactuel=False)
    return _png(superposee)


@application.get('/api/expliquer/{nom:path}')
def expliquer_tuile(nom: str, x: int, y: int, cote: int = 96):
    """Mesures d'explicabilite d'une tuile : attention centrale et test contrefactuel."""
    if etat['modele'] is None:
        raise HTTPException(503, "Modèle non charge")
    source = _source(nom)
    image = _tuile_modele(source, x, y, cote)
    tenseur = inference._en_tenseur([image])
    with etat['verrou']:
        mesures, _, _ = gradcam.expliquer(etat['modele'], image, tenseur)
    mesures['x'], mesures['y'], mesures['cote'] = x, y, cote
    # Reperes mesures sur le test verrouille, pour situer la valeur observee.
    mesures['reperes'] = {
        'ratio_centre_cancer': 1.96,
        'ratio_centre_sain': 0.60,
        'chute_mediane': 0.085,
        'part_chute_superieure_0_1': 0.44,
    }
    return mesures


@application.get('/api/analyse/{nom:path}')
def lire_analyse(nom: str):
    resultat = etat['analyses'].get(nom)
    if resultat is None:
        raise HTTPException(404, "Cette lame n'a pas encore été analysée")
    return resultat


@application.post('/api/decision')
def enregistrer_decision(requete: RequeteDecision):
    """Enregistre la decision humaine. C'est elle qui transforme un calcul en acte."""
    resultat = etat['analyses'].get(requete.lame)
    if resultat is None:
        raise HTTPException(404, "Aucune analyse a valider pour cette lame")
    try:
        decision_id = etat['journal'].enregistrer_decision(
            resultat['analyse_id'], issue=requete.issue,
            commentaire=requete.commentaire or None,
            assistance_active=requete.assistance_active,
            duree_lecture_s=requete.duree_lecture_s,
            operateur=etat['operateur'])
    except journal.IssueInconnue as erreur:
        raise HTTPException(400, str(erreur))
    resultat['decision'] = {'id': decision_id, 'issue': requete.issue}
    return {'decision_id': decision_id, 'issue': requete.issue}


@application.get('/api/audit/{analyse_id}')
def lire_audit(analyse_id: int):
    piste = etat['journal'].piste_audit(analyse_id)
    if piste is None:
        raise HTTPException(404, "Analyse inconnue")
    return piste


# --------------------------------------------------------------------------------------
# Copilote
# --------------------------------------------------------------------------------------

# Le copilote est un service a part (experiments/copilote_llm/prototype/service.py) qui lit
# le meme journal. La visionneuse relaie la question avec l'analyse ouverte : le navigateur
# ne parle qu'a une origine, et dans Docker le copilote reste sur le reseau interne.
# Bibliotheque standard seulement : le serveur n'embarque pas de client HTTP de plus.
COPILOTE_URL = os.environ.get('PATHOS_COPILOTE_URL', 'http://127.0.0.1:8100').rstrip('/')
# Un modele sur processeur seul depasse deux minutes a la premiere question d'une lame.
COPILOTE_DELAI = float(os.environ.get('PATHOS_COPILOTE_DELAI', '330'))


class QuestionCopilote(BaseModel):
    question: str
    analyse_id: int | None = None


def _appeler_copilote(chemin, corps=None, delai=10.0):
    import urllib.error
    import urllib.request
    donnees = json.dumps(corps).encode('utf-8') if corps is not None else None
    requete = urllib.request.Request(f'{COPILOTE_URL}{chemin}', data=donnees,
                                     headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(requete, timeout=delai) as reponse:
            return json.loads(reponse.read().decode('utf-8'))
    except urllib.error.HTTPError as erreur:
        try:
            detail = json.loads(erreur.read().decode('utf-8')).get('detail')
        except ValueError:
            detail = None
        raise HTTPException(erreur.code, detail or 'le copilote a refusé la question')
    except (urllib.error.URLError, TimeoutError, OSError) as erreur:
        raise HTTPException(503, f'copilote injoignable ({type(erreur).__name__})')


@application.get('/api/copilote/sante')
def sante_copilote():
    return _appeler_copilote('/sante')


@application.post('/api/copilote')
def questionner_copilote(entree: QuestionCopilote):
    """La question porte sur l'analyse ouverte : c'est son identifiant qui choisit la fiche de faits."""
    if not entree.question.strip():
        raise HTTPException(400, 'question vide')
    # Le praticien est transmis sous forme d'empreinte : le suivi par utilisateur n'a jamais besoin de son nom.
    operateur = etat.get('operateur')
    utilisateur = hashlib.sha256(operateur.encode('utf-8')).hexdigest()[:16] if operateur else None
    return _appeler_copilote('/question', {'question': entree.question.strip(), 'analyse_id': entree.analyse_id,
                                           'utilisateur': utilisateur, 'origine': 'visionneuse'},
                             delai=COPILOTE_DELAI)


class RetourCopilote(BaseModel):
    trace_id: str
    utile: bool
    commentaire: str | None = None


@application.post('/api/copilote/retour')
def retour_copilote(entree: RetourCopilote):
    """Le pathologiste dit si la reponse lui a servi : relaye au copilote, qui le pose sur la trace."""
    return _appeler_copilote('/retour', {'trace_id': entree.trace_id, 'utile': entree.utile,
                                         'commentaire': (entree.commentaire or '')[:500] or None})


@application.get('/api/journal')
def lire_journal():
    return etat['journal'].statistiques()


# --------------------------------------------------------------------------------------
# Etiquette physique de la lame
# --------------------------------------------------------------------------------------

# Un fichier de scanner ne contient pas que du tissu : il embarque la photo de
# l'ETIQUETTE de la lame de verre, souvent avec son code-barres ou son QR, et une vue
# MACRO du montage. Les visionneuses professionnelles les affichent, et pour une raison
# de fond : l'étiquette est ce qui rattache l'image au morceau de verre reste au
# laboratoire, seule piece legalement primaire dans la plupart des juridictions.
#
# C'est aussi la ou se cachent les mentions manuscrites identifiantes. L'affichage est
# donc explicite et jamais automatique.
LIBELLES_ASSOCIEES = {
    'label': "Étiquette de la lame",
    'macro': "Vue macroscopique",
    'thumbnail': "Vignette du scanner",
}


@application.get('/api/associees/{nom:path}')
def lister_images_associees(nom: str):
    source = _source(nom)
    noms = source.images_associees()
    return {
        'images': [{'cle': cle, 'libelle': LIBELLES_ASSOCIEES.get(cle, cle)}
                   for cle in noms],
        'avertissement': (
            "L'étiquette peut porter des mentions manuscrites identifiantes. Elle "
            "n'est jamais incluse dans un export."
        ) if noms else None,
    }


@application.get('/api/associee/{nom:path}')
def servir_image_associee(nom: str, cle: str = 'label'):
    source = _source(nom)
    tableau = source.image_associee(cle)
    if tableau is None:
        raise HTTPException(404, f"Cette lame ne porte pas d'image « {cle} »")
    return _png(tableau)


@application.post('/api/session')
def ouvrir_session(requete: RequeteSession):
    """Declare le praticien qui va signer.

    Ce n'est PAS un controle d'acces : tout tourne en local, il n'y a rien a proteger
    d'un intrus. C'est une exigence de TRACABILITE. Le journal enregistrait jusqu'ici
    le compte du systeme d'exploitation ; sur un poste partage par trois pathologistes
    qui se relaient, les trois signaient sous le meme nom. Un journal formellement
    complet et pratiquement faux est plus dangereux qu'un journal vide.
    """
    nom = requete.operateur.strip()
    if len(nom) < 2:
        raise HTTPException(400, "Le nom du praticien est requis pour tracer les décisions.")
    fonction = requete.fonction.strip()
    etat['operateur'] = f"{nom} ({fonction})" if fonction else nom
    return {'operateur': etat['operateur']}


@application.get('/api/accueil')
def lire_accueil():
    """Ce qu'il faut savoir avant d'ouvrir la premiere lame."""
    resumes = _resumes_cas()
    infos = etat['infos_modele'] or {}
    return {
        'operateur': etat['operateur'],
        'operateur_systeme': getpass.getuser(),
        'cas': len(resumes),
        'lames': sum(r['lames'] for r in resumes),
        'cas_incomplets': sum(1 for r in resumes if not r['complet']),
        'analysees': len(etat['analyses']),
        'dossier': etat['dossier_lames'],
        'modele': {
            'empreinte': etat['empreinte'],
            'parametres': infos.get('parametres_total'),
            'conforme': (infos.get('coherence') or {}).get('conforme'),
        },
        'version': __version__,
        'destination_usage': DESTINATION_USAGE,
    }


@application.get('/api/qr/{nom:path}')
def lire_qr(nom: str, cle: str = 'label'):
    """Decode le code de l'etiquette et le confronte au dossier ouvert.

    Le but n'est pas cosmetique : il est de detecter qu'on a ouvert la lame d'une AUTRE
    patiente. Le resultat est rendu tel quel, sans jamais conclure a la place de
    l'operateur : les nomenclatures de laboratoire ne coincident pas toujours avec un
    nom de fichier, et une alerte souvent fausse finit par etre ignoree.

    OpenCV n'est pas une dependance garantie de ce logiciel : le tuilage reimplemente
    Otsu en numpy pur pour cette raison. Son absence est donc un cas normal.
    """
    try:
        import cv2
    except ImportError:
        return {'disponible': False,
                'raison': "Lecture de code indisponible : opencv-python n'est pas installe."}

    source = _source(nom)
    tableau = source.image_associee(cle)
    if tableau is None:
        return {'disponible': False,
                'raison': f"Cette lame ne porte pas d'image « {cle} »."}

    texte, _, _ = cv2.QRCodeDetector().detectAndDecode(tableau[:, :, ::-1])
    if not texte:
        return {'disponible': True, 'trouve': False,
                'raison': "Aucun code lisible sur l'étiquette."}

    attendu = os.path.basename(os.path.dirname(nom)) or os.path.splitext(
        os.path.basename(nom))[0]
    return {
        'disponible': True,
        'trouve': True,
        'contenu': texte,
        'attendu': attendu,
        'concorde': attendu.lower() in texte.lower() or texte.lower() in attendu.lower(),
    }


@application.get('/api/statut/{nom:path}')
def lire_statut(nom: str):
    cle = _statut(nom)
    return {'statut': cle, 'libelle': STATUTS[cle]}


@application.get('/api/profil')
def lire_profil():
    """Profil du laboratoire : ce qui se calibre et ce qui ne se touche pas."""
    return etat['profil'].resume()


@application.post('/api/profil')
def enregistrer_profil(requete: RequeteProfil):
    """Applique une calibration locale.

    Les parametres verrouilles ne sont pas exposes en ecriture. Sous IVDR, modifier
    un seuil de decision est une modification du dispositif : un logiciel qui le
    laisserait regler dans un ecran de preferences transformerait chaque laboratoire
    en fabricant sans qu'il le sache.
    """
    voulu = (requete.dossier_surveille or '').strip()
    cible = os.path.abspath(voulu if voulu and os.path.isdir(voulu)
                            else etat['dossier_lancement'])
    if cible != etat['dossier_lames'] and etat['verrou'].locked():
        # Changer de dossier ferme les lames ouvertes, dont celle en cours d'analyse.
        raise HTTPException(409, "Une analyse est en cours : le dossier de travail se "
                                 "change une fois l'analyse terminée.")
    try:
        etat['profil'].enregistrer(requete.model_dump(), operateur=etat['operateur'])
    except ValueError as erreur:
        raise HTTPException(400, str(erreur))
    _appliquer_dossier_surveille()
    return etat['profil'].resume()


# --------------------------------------------------------------------------------------
# Arrivee des lames : le scanner depose, le logiciel constate
# --------------------------------------------------------------------------------------

def _appliquer_dossier_surveille():
    """Le dossier surveille du profil, s'il existe, devient le dossier de travail.

    Aucun scanner ne previent le logiciel qu'une lame est prete : le seul mecanisme
    universel est le systeme de fichiers. Le dossier de travail est donc surveille en
    permanence, et le laboratoire peut le remplacer par le dossier de depot de son
    scanner sans relancer le serveur.
    """
    profil = etat['profil'].donnees if etat['profil'] else {}
    voulu = profil.get('dossier_surveille') or ''
    cible = os.path.abspath(voulu if voulu and os.path.isdir(voulu)
                            else etat['dossier_lancement'])
    if etat['surveillance'] is not None:
        etat['surveillance'].arreter()
    if cible != etat['dossier_lames']:
        # Changer de dossier de travail invalide les lames ouvertes : leurs noms ne
        # designent plus les memes fichiers. Les lames ouvertes a la main, elles,
        # portent leur chemin complet et restent valides.
        for nom in list(etat['sources']):
            if not nom.startswith(PREFIXE_OUVERTE):
                _fermer_source(nom)
                etat['index'].pop(nom, None)
        etat['dossier_lames'] = cible
    etat['surveillance'] = surveillance.Surveillance(cible).demarrer()


@application.get('/api/calcul')
def lire_calcul():
    """Etat de la file de calcul des representations : en attente, en cours, terminees, echecs."""
    return etat['file_calcul'].resume()


def _calculer_les_arrivees():
    """Toutes les 15 s : chaque lame arrivee et prete entre dans la file, si la branche est active.

    Le verdict est ainsi pret quand le pathologiste ouvre la lame, sans qu'il ait rien demande.
    """
    while True:
        time.sleep(15)
        try:
            moteurs = (etat['profil'].donnees.get('moteurs', {}) if etat['profil'] else {})
            if moteurs.get('mode_lame_entiere', 'desactivee') == 'desactivee' or etat['surveillance'] is None:
                continue
            suivi = etat['surveillance'].etat()
            for arrivee in suivi.get('arrivees', []):
                if arrivee.get('prete'):
                    etat['file_calcul'].demander(os.path.join(suivi['dossier'], arrivee['lame']))
        except Exception:
            pass


threading.Thread(target=_calculer_les_arrivees, name='arrivees-vers-calcul', daemon=True).start()


@application.get('/api/surveillance')
def lire_surveillance():
    """Lames arrivees dans le dossier de travail depuis le demarrage, et leur etat.

    Une lame est declaree prete quand sa taille n'a plus change depuis un delai
    fixe. C'est une heuristique : aucun fabricant ne signale la fin d'un export.
    """
    if etat['surveillance'] is None:
        return {'active': False, 'dossier': etat['dossier_lames'], 'arrivees': [],
                'pretes': 0, 'en_cours_ecriture': 0, 'mecanisme': 'aucun'}
    return {**etat['surveillance'].etat(),
            'dossier_lancement': etat['dossier_lancement'],
            'dossier_surveille_profil': (etat['profil'].donnees.get('dossier_surveille')
                                         if etat['profil'] else '')}


# --------------------------------------------------------------------------------------
# Moteurs : ce qui tourne reellement sur ce poste, branche par branche
# --------------------------------------------------------------------------------------

class RequeteMoteurs(BaseModel):
    mode_lame_entiere: str = 'desactivee'
    serveur_representations: str = ''


def _etat_moteurs():
    """Etat verifie des deux branches. Rien n'y est suppose : chaque ligne est un
    fait constate sur ce poste (fichier present, module importable, jeton pose)."""
    import importlib.util
    moteurs = etat['profil'].donnees.get('moteurs', {})
    infos = etat['infos_modele'] or {}
    dernier_cout, derniere_coloration = None, None
    for resultat in etat['analyses'].values():
        dernier_cout = (resultat.get('inference') or {}).get('ms_par_tuile', dernier_cout)
        derniere_coloration = resultat.get('coloration') or derniere_coloration
    try:
        import torch
        fils = torch.get_num_threads()
    except Exception:
        fils = None

    try:
        checkpoint = lame_entiere.trouver_poids(telecharger=False)
    except FileNotFoundError:
        checkpoint = None
    representations = 0
    for racine, _, fichiers in os.walk(etat['dossier_lames']):
        representations += sum(1 for f in fichiers if f.lower().endswith(lame_entiere.SUFFIXES))
    cache_encodeur = os.path.expanduser(
        '~/.cache/huggingface/hub/models--' + lame_entiere.DEPOT_ENCODEUR.replace('/', '--'))

    return {
        'fragment': {
            'nom': 'ConvNeXt-Tiny + tête résiduelle',
            'charge': etat['modele'] is not None,
            'empreinte': etat['empreinte'],
            'parametres': infos.get('parametres_total'),
            'conforme': bool((infos.get('coherence') or {}).get('conforme')),
            'execution': 'CPU local, aucune donnée ne sort du poste',
            'fils': fils,
            'ms_par_tuile': dernier_cout,
            'protocole': 'TTA ×5, Monte Carlo 30 passes dans la bande [0,05 ; 0,95], '
                         'balayage en deux passes',
            'licence': 'poids entraînés dans ce projet, distribués sous licence MIT',
        },
        'lame_entiere': {
            'nom': 'H-optimus-0 (gelé, ViT-g/14) + agrégateur ABMIL',
            'mode': moteurs.get('mode_lame_entiere', 'desactivee'),
            'serveur_representations': moteurs.get('serveur_representations', ''),
            'abmil_checkpoint': checkpoint,
            'representations_disponibles': representations,
            'encodeur_local': {
                'timm': importlib.util.find_spec('timm') is not None,
                'jeton_hf': bool(os.environ.get('HF_TOKEN')),
                # Le dossier peut ne contenir que config.json : seuls les poids comptent.
                'poids_en_cache': any(f.endswith(('.safetensors', '.bin')) for _, _, fichiers
                                      in os.walk(cache_encodeur) for f in fichiers),
            },
            'licence': 'H-optimus-0 : Apache 2.0, usage commercial autorisé',
            'note': "Les représentations se calculent une fois par lame, sur le serveur GPU "
                    "du laboratoire : python -m pathos.lame_entiere extraire LAME. Elles se "
                    "déposent à côté de la lame (LAME_hoptimus0.pt).",
        },
        'coloration': {
            'methode': 'Macenko, matrice estimée par lame sur une mosaïque de 200 tuiles',
            'reference_site': etat['profil'].donnees.get('reference_coloration'),
            'derniere': derniere_coloration,
        },
    }


@application.get('/api/moteurs')
def lire_moteurs():
    return _etat_moteurs()


@application.post('/api/moteurs')
def enregistrer_moteurs(requete: RequeteMoteurs):
    """Choix du mode de la branche lame entiere, journalise dans le profil."""
    try:
        etat['profil'].enregistrer({'moteurs': requete.model_dump()},
                                   operateur=etat['operateur'])
    except ValueError as erreur:
        raise HTTPException(400, str(erreur))
    return _etat_moteurs()


@application.get('/api/annotations/{nom:path}')
def lister_annotations(nom: str):
    return etat['annotations'].resume(nom)


@application.post('/api/annotations')
def ajouter_annotation(requete: RequeteAnnotation):
    """Enregistre une marque du praticien, signee et horodatee.

    Une annotation n'est pas un ornement : c'est la trace qu'une personne a regarde
    cet endroit a ce moment. Elle appartient donc au registre d'audit, pas au
    navigateur, ou elle serait perissable et invérifiable.
    """
    try:
        identifiant = etat['annotations'].ajouter(
            requete.lame, requete.type, requete.geometrie,
            auteur=etat['operateur'], texte=requete.texte,
            mesure_um=requete.mesure_um)
    except annotations.TypeInconnu as erreur:
        raise HTTPException(400, str(erreur))
    return {'id': identifiant}


@application.delete('/api/annotations/{identifiant}')
def supprimer_annotation(identifiant: int):
    # Rien n'est efface : la suppression est datee et signee. Dans un registre
    # destine a l'audit, faire disparaitre une trace est exactement ce qu'il ne
    # faut pas pouvoir faire.
    etat['annotations'].supprimer(identifiant, etat['operateur'])
    return {'supprimee': identifiant}


@application.get('/api/limites')
def lire_limites():
    """Ce que le systeme ne sait pas faire, avec les sources.

    Servi par l'API et non ecrit en dur dans l'interface : une limite qui vit dans le
    code de rendu finit par diverger de la realite du modele.
    """
    return {'limites': LIMITES, 'destination_usage': DESTINATION_USAGE}


# --------------------------------------------------------------------------------------
# Le cas comme unite de travail
# --------------------------------------------------------------------------------------

@application.get('/api/cas')
def lister_cas():
    """Liste de travail par patiente, et non par lame.

    Une piece operatoire donne plusieurs prelevements, chaque prelevement plusieurs
    lames, et l'ensemble produit un seul compte rendu. Presenter une liste plate de
    lames est une vue d'ingenieur, pas de praticien.
    """
    return {'cas': _resumes_cas()}


# --------------------------------------------------------------------------------------
# Ouvrir une lame a la main : un disque, un partage, une cle. Rien n'est copie.
# --------------------------------------------------------------------------------------
#
# Dans un service equipe, la lame arrive du scanner dans le dossier surveille et le
# praticien travaille dans une liste : il n'ouvre jamais de fichier. Mais un praticien
# qui apporte une lame sur un disque, un partage ou une cle doit pouvoir la lire sans
# la deplacer. Le navigateur ne connait pas les chemins de la machine ; le serveur,
# lui, tourne sur ce poste et parcourt ses disques a sa place. Les lames ouvertes ainsi
# sont memorisees dans le journal : elles reviennent au prochain demarrage, tant que
# leur fichier existe, et se retirent d'un geste.

PREFIXE_OUVERTE = 'ouvertes/'
CHEMIN_OUVERTES = os.path.join(RACINE, 'journal', 'lames_ouvertes.json')
DOSSIERS_CACHES = ('.', '$', '~$')
NOMS_CACHES = {'system volume information', 'recovery', 'perflogs'}


class RequeteOuvrir(BaseModel):
    chemin: str


def _charger_ouvertes():
    if not os.path.exists(CHEMIN_OUVERTES):
        return {}
    try:
        with open(CHEMIN_OUVERTES, encoding='utf-8') as flux:
            entrees = json.load(flux)
    except (OSError, ValueError):
        return {}
    # Une lame dont le fichier a disparu (cle debranchee, partage indisponible) reste
    # en liste, marquee absente : la retirer en silence ferait croire qu'on l'a perdue.
    return {e['nom']: e for e in entrees
            if isinstance(e, dict) and e.get('nom') and e.get('chemin')}


def _sauver_ouvertes():
    _ecrire_json_atomique(CHEMIN_OUVERTES, list(etat['ouvertes'].values()))


def _exiger_poste_local():
    """Le parcours des disques n'est offert qu'au poste qui heberge le serveur.

    Servi sur le reseau, il exposerait l'arborescence de la machine a quiconque
    atteint le port : on le refuse plutot que de le restreindre.
    """
    if etat.get('hote', '127.0.0.1') not in ('127.0.0.1', 'localhost', '::1'):
        raise HTTPException(403, "Le parcours des disques n'est offert que depuis ce "
                                 "poste : le serveur est exposé au réseau.")


def _cas_ouverte(nom, entree):
    """Une lame ouverte a la main se presente comme un cas d'une lame."""
    return {
        'identifiant': PREFIXE_OUVERTE + nom,
        'libelle': nom,
        'chemin': entree['chemin'],
        'disponible': os.path.exists(entree['chemin']),
        'accession': nom,
        'tissu': lame.fabricant(nom) or 'lame',
        'prelevement': 'non renseigne',
        'prelevements': 1,
        'lames': 1,
        'lames_attendues': 1,
        'complet': True,
        'colorations': [],
        'ouverte': True,
        'ouverte_le': entree.get('ouverte_le'),
        'par': entree.get('par'),
    }


def _resumes_cas():
    resumes = [c.resume() for c in cas.recenser(etat['dossier_lames'])]
    ouvertes = sorted(etat['ouvertes'].items(),
                      key=lambda e: e[1].get('ouverte_le') or '', reverse=True)
    return resumes + [_cas_ouverte(nom, entree) for nom, entree in ouvertes]


def _entree_parcours(chemin, nom):
    """Decrit une entree de dossier, ou None si elle n'interesse pas un praticien."""
    if nom.startswith(DOSSIERS_CACHES) or nom.lower() in NOMS_CACHES:
        return None
    if os.path.isdir(chemin):
        if lame.fichiers_dicom(chemin):
            genre = 'serie_dicom'
        elif lame.est_dossier_compagnon(chemin):
            return None          # les pixels d'un MIRAX : on ouvre le .mrxs a cote
        else:
            genre = 'dossier'
    elif lame.est_fichier_lame(nom):
        genre = 'lame'
    else:
        return None
    entree = {'nom': nom, 'chemin': chemin, 'type': genre, 'octets': None,
              'fabricant': lame.fabricant(nom) if genre == 'lame' else
              ('DICOM' if genre == 'serie_dicom' else None)}
    try:
        if genre == 'lame':
            entree['octets'] = os.path.getsize(chemin)
            # Un .mrxs n'est qu'un index de quelques dizaines de ko : les pixels sont
            # dans le dossier compagnon, dont la taille est celle qui compte.
            compagnon = os.path.splitext(chemin)[0]
            if nom.lower().endswith('.mrxs') and os.path.isdir(compagnon):
                entree['octets'] += sum(
                    os.path.getsize(os.path.join(compagnon, f))
                    for f in os.listdir(compagnon)
                    if os.path.isfile(os.path.join(compagnon, f)))
        elif genre == 'serie_dicom':
            entree['octets'] = sum(os.path.getsize(os.path.join(chemin, f))
                                   for f in lame.fichiers_dicom(chemin))
    except OSError:
        pass
    return entree


def _racines():
    """Point de depart du parcours : disques, puis raccourcis utiles."""
    entrees = []
    if hasattr(os, 'listdrives'):
        disques = os.listdrives()
    else:                                                    # pragma: no cover
        disques = ['/']
    for disque in disques:
        entrees.append({'nom': disque, 'chemin': disque, 'type': 'lecteur',
                        'octets': None, 'fabricant': None})
    maison = os.path.expanduser('~')
    raccourcis = [('Dossier de travail', etat['dossier_lames']),
                  ('Bureau', os.path.join(maison, 'Desktop')),
                  ('Téléchargements', os.path.join(maison, 'Downloads')),
                  ('Documents', os.path.join(maison, 'Documents'))]
    for libelle, chemin in raccourcis:
        if chemin and os.path.isdir(chemin):
            entrees.append({'nom': libelle, 'chemin': chemin, 'type': 'dossier',
                            'octets': None, 'fabricant': None, 'raccourci': True})
    return entrees


def _segments(chemin):
    from pathlib import Path
    parties = Path(chemin).parts
    segments, courant = [], ''
    for partie in parties:
        courant = os.path.join(courant, partie) if courant else partie
        segments.append({'nom': partie.rstrip('\\/') or partie, 'chemin': courant})
    return segments


def _recents():
    ouvertes = sorted(etat['ouvertes'].values(),
                      key=lambda e: e.get('ouverte_le') or '', reverse=True)
    return [{'nom': e['nom'], 'chemin': e['chemin']} for e in ouvertes[:6]]


@application.get('/api/parcourir')
def parcourir(chemin: str = ''):
    """Contenu d'un dossier du poste : sous-dossiers, lames, series DICOM.

    Vide : les disques et quelques raccourcis. Un chemin de lame : son dossier, avec
    la lame designee pour qu'elle soit choisie d'avance.
    """
    _exiger_poste_local()
    chemin = (chemin or '').strip().strip('"')
    if not chemin:
        return {'chemin': '', 'segments': [], 'entrees': _racines(), 'recents': _recents(),
                'lame': None}
    chemin = os.path.abspath(chemin)
    designee = None
    if lame.est_lame(chemin):
        designee = _entree_parcours(chemin, os.path.basename(chemin))
        chemin = os.path.dirname(chemin)
    if not os.path.isdir(chemin):
        raise HTTPException(404, f"Dossier introuvable : {chemin}")
    try:
        noms = os.listdir(chemin)
    except PermissionError:
        raise HTTPException(403, f"Accès refusé par le système : {chemin}")
    except OSError as erreur:
        raise HTTPException(400, f"Dossier illisible : {erreur}")
    entrees = [e for e in (_entree_parcours(os.path.join(chemin, n), n) for n in noms) if e]
    ordre = {'dossier': 0, 'serie_dicom': 1, 'lame': 1}
    entrees.sort(key=lambda e: (ordre.get(e['type'], 2), e['nom'].lower()))
    parent = os.path.dirname(chemin)
    return {
        'chemin': chemin,
        'parent': parent if parent != chemin else '',
        'segments': _segments(chemin),
        'entrees': entrees,
        'recents': _recents(),
        'lame': designee,
    }


@application.post('/api/ouvrir')
def ouvrir_lame(requete: RequeteOuvrir):
    """Ajoute une lame du poste a la liste de travail, sans la copier.

    Le lecteur est sollicite tout de suite : une lame qu'il refuse est refusee ici,
    avec son motif, plutot que d'apparaitre en liste et d'echouer au clic.
    """
    _exiger_poste_local()
    chemin = os.path.abspath((requete.chemin or '').strip().strip('"'))
    if not os.path.exists(chemin):
        raise HTTPException(404, f"Introuvable sur ce poste : {chemin}")
    if not lame.est_lame(chemin):
        raise HTTPException(400, "Ce n'est pas une lame : attendu un fichier de scanner ("
                            + ', '.join(lame.EXTENSIONS_LAME + lame.EXTENSIONS_ISYNTAX)
                            + ") ou un dossier de série DICOM.")
    nom = os.path.basename(os.path.normpath(chemin))
    deja = etat['ouvertes'].get(nom)
    if deja and os.path.normcase(deja['chemin']) != os.path.normcase(chemin):
        # Deux fichiers du meme nom sur deux disques : on distingue par le dossier.
        nom = f"{nom} ({os.path.basename(os.path.dirname(chemin)) or 'racine'})"
    identifiant = PREFIXE_OUVERTE + nom
    # Le lecteur est sollicite avant l'inscription : une lame refusee n'entre pas.
    etat['ouvertes'][nom] = {'nom': nom, 'chemin': chemin}
    try:
        _source(identifiant)
    except HTTPException:
        etat['ouvertes'].pop(nom, None)
        raise
    etat['ouvertes'][nom] = {
        'nom': nom, 'chemin': chemin,
        'ouverte_le': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'par': etat['operateur'],
    }
    _sauver_ouvertes()
    return _cas_ouverte(nom, etat['ouvertes'][nom])


@application.delete('/api/ouvrir/{nom:path}')
def retirer_lame(nom: str):
    """Retire une lame ouverte a la main. Le fichier reste ou il est, le journal aussi."""
    if nom not in etat['ouvertes']:
        raise HTTPException(404, f"Lame « {nom} » absente de la liste")
    identifiant = PREFIXE_OUVERTE + nom
    if _lame_en_analyse() == identifiant:
        raise HTTPException(409, "Cette lame est en cours d'analyse : elle se retire une "
                                 "fois l'analyse terminée.")
    etat['ouvertes'].pop(nom)
    _fermer_source(identifiant)
    etat['index'].pop(identifiant, None)
    _sauver_ouvertes()
    return {'retiree': nom, 'restantes': len(etat['ouvertes'])}


@application.get('/api/cas/{identifiant}')
def decrire_cas(identifiant: str):
    for dossier in cas.recenser(etat['dossier_lames']):
        if dossier.identifiant == identifiant:
            detail = dossier.detail()
            # Une lame deja analysee doit se voir dans l'arborescence, sinon on la
            # rouvre sans le savoir.
            for prelevement in detail['arborescence']:
                for feuille in prelevement['lames']:
                    # Cle en barre oblique, comme celle que le client envoie : avec
                    # os.path.join, Windows produisait un antislash et aucune lame
                    # d'un cas multi-lames ne retrouvait son analyse au rechargement.
                    reference = f"{identifiant}/{feuille['fichier']}"
                    feuille['analysee'] = (reference in etat['analyses']
                                           or feuille['fichier'] in etat['analyses'])
                    cle = (reference if reference in etat['analyses']
                           else feuille['fichier'])
                    feuille['statut'] = _statut(cle)
                    feuille['statut_libelle'] = STATUTS[feuille['statut']]
            return detail
    raise HTTPException(404, f"Cas « {identifiant} » introuvable")


# --------------------------------------------------------------------------------------
# Verdict a l'echelle de la lame
# --------------------------------------------------------------------------------------

# Etats d'une lame dans la journee de travail. Une liste de fichiers ne se pilote
# pas : sur cinquante cas, le praticien a besoin de savoir ou il en est. Le statut
# se DEDUIT de l'état réel du journal, il n'est jamais saisi a la main.
STATUTS = {
    'a_lire': "À lire",
    'en_cours': "Analysée, non validée",
    'signe': "Validée",
}


def _statut(nom):
    resultat = etat['analyses'].get(nom)
    if resultat is None:
        return 'a_lire'
    return 'signe' if resultat.get('decision') else 'en_cours'


def _reseau_verdict():
    """Charge le reseau ABMIL au premier appel, jamais au demarrage."""
    if etat['verdict_lame'] is None:
        etat['verdict_lame'] = lame_entiere.VerdictLame()
    return etat['verdict_lame']


@application.get('/api/verdict/{nom:path}')
def verdict_lame(nom: str):
    """Verdict de lame par apprentissage a instances multiples.

    A distinguer strictement du regroupement de regions : celui-ci declare une lame
    positive des qu'une tuile franchit 0,5, la ou le modele apprend a ponderer les
    tuiles. Les deux ne mesurent pas la meme chose et ne sont pas comparables.
    """
    mode = etat['profil'].donnees.get('moteurs', {}).get('mode_lame_entiere', 'desactivee')
    if mode == 'desactivee':
        return lame_entiere.resume_indisponible(
            "Branche lame entière désactivée pour cet établissement. Elle s'active "
            "dans Réglages, section Modèles et moteurs.")
    if mode == 'distant':
        return lame_entiere.resume_indisponible(
            "Serveur de représentations distant déclaré mais non connecté dans cette "
            "version : déposer les représentations à côté des lames.")
    source = _source(nom)
    chemin = lame_entiere.chemin_representations(source.chemin)
    if chemin is None:
        # Representations absentes : la lame entre dans la file de calcul, et la visionneuse
        # affiche l'avancement au lieu d'une consigne a executer a la main.
        calcul = etat['file_calcul'].demander(source.chemin) or {}
        if calcul.get('etat') in ('en_attente', 'en_cours'):
            resume = lame_entiere.resume_indisponible(
                "Représentations H-optimus-0 en cours de calcul sur ce poste : le verdict s'affichera seul.")
            resume['calcul'] = calcul
            return resume
        raison = calcul.get('raison') or (
            "Aucun fichier de représentations H-optimus-0 à côté de la lame. Attendu : "
            f"{os.path.splitext(os.path.basename(source.chemin))[0]}_hoptimus0.pt.")
        resume = lame_entiere.resume_indisponible(raison)
        resume['calcul'] = calcul
        return resume

    try:
        features, coords, cote, empreinte = lame_entiere.charger_representations(chemin)
        resultat = _reseau_verdict().predire(features, empreinte=empreinte)
    except (ValueError, FileNotFoundError) as erreur:
        return lame_entiere.resume_indisponible(str(erreur))

    resultat['disponible'] = True
    resultat['representations'] = os.path.basename(chemin)
    resultat['empreinte_extraction'] = empreinte
    resultat['decisives'] = _reseau_verdict().tuiles_decisives(resultat, coords=coords, cote_px=cote)
    # L'attention complete pese autant que le reste de la reponse : on ne renvoie que
    # les poids, l'interface n'a besoin de rien d'autre pour dessiner la carte.
    resultat['attention'] = [round(poids, 6) for poids in resultat['attention']]
    return resultat


# --------------------------------------------------------------------------------------
# Compte rendu
# --------------------------------------------------------------------------------------

def _lignes_compte_rendu(nom, resultat):
    """Compte rendu en texte brut, deterministe et collable dans un SGL.

    Texte et non PDF : aucun laboratoire ne recopie a la main, et un format binaire
    interdirait la comparaison de deux comptes rendus par simple diff.
    """
    conclusion = resultat['conclusion']
    tuilage_ = resultat['tuilage']
    inference_ = resultat['inference']
    decision = resultat.get('decision')

    lignes = [
        'COMPTE RENDU ASSISTE PAR ORDINATEUR',
        '=' * 74,
        '',
        f"Lame                 {nom}",
        f"Analyse              n° {resultat['analyse_id']}",
        f"Logiciel             Pathos Pro {__version__}",
        f"Empreinte du modèle  {etat['empreinte']}",
        f"Profil laboratoire   {etat['profil'].empreinte}"
        + (f" ({etat['profil'].donnees['laboratoire']})"
           if etat['profil'].donnees.get('laboratoire') else ''),
        '',
        'PROPOSITION DU SYSTEME',
        '-' * 74,
        f"  {conclusion['titre']}",
        f"  {conclusion['detail']}",
    ]
    if conclusion.get('implication'):
        lignes.append(f"  Implication connue : {conclusion['implication']}")

    lignes += [
        '',
        'ELEMENTS MESURES',
        '-' * 74,
        f"  Positions examinees     {tuilage_['tuiles_examinees']} (tuilage)",
        f"  Tuiles porteuses        {tuilage_['tuiles_retenues']}",
        f"  Couverture tissulaire   {tuilage_['couverture_tissulaire']:.1%}",
        f"  Tuiles floues           {tuilage_['tuiles_floues']}",
        # Le denominateur des tuiles signalees est le nombre de tuiles ANALYSEES
        # (reperage puis examen dense), pas celui du tuilage : sans lui, un lecteur
        # du seul document lisait 51 signalees pour 19 porteuses.
        f"  Tuiles analysées        {inference_.get('tuiles', 'n. d.')}",
        f"  Signalées à relire      {inference_.get('a_relire', 'n. d.')} "
        f"sur {inference_.get('tuiles', 'n. d.')} analysées",
        f"  Régions retenues        {len(resultat['regions'])}",
    ]

    alertes = tuilage_.get('alertes') or []
    if alertes:
        lignes += ['', 'ALERTES', '-' * 74]
        lignes += [f"  - {alerte}" for alerte in alertes]

    marques = etat['annotations'].resume(nom)
    if marques['total']:
        lignes += ['', 'ANNOTATIONS DU PRATICIEN', '-' * 74]
        for marque in marques['annotations']:
            detail = f" : {marque['texte']}" if marque['texte'] else ''
            mesure = (f" · {marque['mesure_um']:.0f} µm"
                      if marque['mesure_um'] else '')
            lignes.append(f"  [{marque['horodatage']}] {marque['auteur']} : "
                          f"{marque['libelle_type']}{mesure}{detail}")

    lignes += ['', 'DECISION DU PATHOLOGISTE', '-' * 74]
    if decision:
        lignes.append(f"  Issue : {decision['issue']}")
    else:
        # L'absence de decision doit se lire, sinon un compte rendu non valide circule
        # comme s'il l'etait.
        lignes.append("  AUCUNE DECISION ENREGISTREE. Ce document n'est pas valide.")

    lignes += [
        '',
        'LIMITES DECLAREES',
        '-' * 74,
    ]
    for limite in LIMITES:
        lignes.append(f"  - {limite['titre']}")
        lignes.append(f"    {limite['source']}")

    lignes += ['', '=' * 74, DESTINATION_USAGE, '']
    return '\n'.join(lignes)


@application.get('/api/compte-rendu/{nom:path}')
def exporter_compte_rendu(nom: str):
    resultat = etat['analyses'].get(nom)
    if resultat is None:
        raise HTTPException(404, "Cette lame n'a pas encore été analysée")
    texte = _lignes_compte_rendu(nom, resultat)
    fichier = f"compte_rendu_{os.path.splitext(nom)[0].replace(os.sep, '_')}.txt"
    return Response(texte, media_type='text/plain; charset=utf-8',
                    headers={'Content-Disposition': f'attachment; filename="{fichier}"'})


def _heure_locale(horodatage):
    """« 2026-11-12T21:32:48+00:00 » devient « 12/11/2026 22:32:48 », à l'heure du poste."""
    import datetime
    try:
        return datetime.datetime.fromisoformat(horodatage).astimezone().strftime('%d/%m/%Y %H:%M:%S')
    except (TypeError, ValueError):
        return horodatage or 'non horodaté'


def _duree(secondes):
    if not secondes:
        return None
    minutes, reste = divmod(int(round(secondes)), 60)
    return f'{minutes} min {reste:02d} s' if minutes else f'{reste} s'


def _nombre_fr(valeur, decimales):
    return f'{valeur:.{decimales}f}'.replace('.', ',')


def _contexte_compte_rendu(nom, resultat):
    """Rassemble ce que le compte rendu PDF affiche : analyse, journal, cas, traçabilité.

    Rien n'est recalculé ici : chaque valeur vient de l'analyse montrée à l'écran ou du journal d'audit.
    La catégorie de taille et son implication pN ne sont PAS reprises : le document les laisse au pathologiste.
    """
    import datetime
    import statistics

    piste = etat['journal'].piste_audit(resultat['analyse_id']) or {}
    analyse = piste.get('analyse') or {}
    decisions = piste.get('decisions') or []
    derniere = decisions[-1] if decisions else None
    tuilage_, inference_ = resultat['tuilage'], resultat['inference']
    fichier = os.path.basename(nom)

    # Le cas et le bloc d'origine, tels que la liste de travail les connaît.
    infos_cas, bloc, coloration_lame = None, 'non renseigné', 'non renseignée'
    for dossier in cas.recenser(etat['dossier_lames']):
        detail = dossier.detail()
        for prelevement in detail.get('arborescence', []):
            for feuille in prelevement['lames']:
                if feuille['fichier'] == fichier:
                    infos_cas = detail
                    bloc = f"{prelevement['numero']} · {prelevement['nature']}"
                    coloration_lame = feuille['libelle']
    tailles = [r['taille_mm'] for r in resultat['regions'] if r.get('taille_mm') is not None]
    etat_conclusion = resultat['conclusion'].get('etat')
    if etat_conclusion == 'mesuree':
        verdict = 'Tissu suspect détecté'
    elif etat_conclusion == 'aucune_region':
        verdict = 'Tissu suspect non détecté'
    else:
        verdict = "Régions signalées, étendue non mesurable : échelle de la lame inconnue"
    if tailles:
        plus_grande = max(tailles)
        etendue = '< 0,1 mm' if plus_grande < 0.05 else f"{_nombre_fr(plus_grande, 1)} mm"
    else:
        etendue = 'sans objet'
    analysees, a_relire = inference_.get('tuiles'), inference_.get('a_relire')
    signalees = f'{a_relire} sur {analysees} analysées' if analysees else 'non disponible'

    impression = LIBELLES_IMPRESSION_CR.get(analyse.get('impression_prealable'), 'non enregistrée')
    analyse_le = _heure_locale(analyse.get('horodatage'))
    chronologie = [
        ('Impression initiale', impression, analyse_le, bool(analyse.get('impression_prealable'))),
        ('Assistance activée', 'après impression', analyse_le, True),
        ('Relecture', f'{a_relire} tuiles signalées' if a_relire is not None else 'non mesurée',
         f'{len(resultat["regions"])} régions', True),
        ('Décision', compte_rendu.LIBELLES_ISSUE.get(derniere['issue'], derniere['issue']) if derniere else 'en attente',
         _heure_locale(derniere['horodatage']) if derniere else 'aucune décision enregistrée', bool(derniere)),
    ]
    decision = None
    if derniere:
        decision = {'libelle': compte_rendu.LIBELLES_ISSUE.get(derniere['issue'], derniere['issue']),
                    'commentaire': derniere.get('commentaire'), 'operateur': derniere.get('operateur'),
                    'horodatage': _heure_locale(derniere.get('horodatage')),
                    'assistance': derniere.get('assistance_active'), 'duree': _duree(derniere.get('duree_lecture_s'))}

    probabilites = [t['p'] for t in resultat.get('tuiles', [])]
    sigmas = sorted(t['sigma'] for t in resultat.get('tuiles', []) if t.get('mesuree'))
    infos_coloration = resultat.get('coloration')
    texte = _lignes_compte_rendu(nom, resultat)
    tracabilite = [
        ('Logiciel', f'Pathos Pro {__version__}', False),
        ('Modèle des tuiles', f"ConvNeXt-Tiny, empreinte {etat['empreinte']}", False),
        ('Profil du laboratoire', etat['profil'].empreinte, True),
        ('Normalisation', (f"Macenko, rapport H:E {_nombre_fr(infos_coloration['ratio_he'], 3)}"
                           if infos_coloration else 'non appliquée'), False),
        ('Balayage', 'deux passes, repérage puis examen dense' if resultat.get('balayage') else 'examen dense', False),
        ('Tuilage', (f"{tuilage_['tuiles_examinees']} positions, {tuilage_['tuiles_retenues']} tuiles porteuses, "
                     f"couverture {_nombre_fr(100 * tuilage_['couverture_tissulaire'], 1)} %"), False),
        ('Seuil de signalement', '0,5 par tuile', False),
        ('Score maximal par tuile', _nombre_fr(max(probabilites), 4) if probabilites else 'non disponible', False),
        ('Incertitude médiane', _nombre_fr(statistics.median(sigmas), 4) if sigmas else 'non mesurée', False),
        ("Journal d'audit", (f"analyse n° {resultat['analyse_id']}"
                             + (f", décision n° {derniere['id']}" if derniere else ', sans décision')), False),
        ('SHA-256 du texte brut', hashlib.sha256(texte.encode('utf-8')).hexdigest(), True),
    ]
    emis = datetime.datetime.now()
    numero = f"CR-{resultat['analyse_id']:06d}"
    version = max(1, len(decisions))
    accession = (infos_cas or {}).get('accession') or 'examen non renseigné'
    return {
        'numero': numero, 'version': version, 'emis_le': emis.strftime('%d/%m/%Y %H:%M'),
        'laboratoire': etat['profil'].donnees.get('laboratoire'),
        'demo': 'lames_demo' in (analyse.get('source_chemin') or ''),
        'cas': infos_cas, 'operateur': analyse.get('operateur'),
        'analyse_id': resultat['analyse_id'], 'analyse_le': analyse_le,
        'lame': {'nom': os.path.splitext(fichier)[0], 'fichier': fichier, 'bloc': bloc,
                 'coloration': coloration_lame,
                 'couverture': f"{_nombre_fr(100 * tuilage_['couverture_tissulaire'], 1)} %",
                 'floues': tuilage_.get('tuiles_floues', 'n. d.'),
                 'statut': 'Validée' if derniere else 'Analysée, non validée'},
        'chronologie': chronologie,
        'proposition': {'resultat': verdict, 'regions': len(resultat['regions']), 'etendue': etendue,
                        'signalees': signalees},
        'decision': decision,
        'tracabilite': tracabilite,
        'alertes': tuilage_.get('alertes') or [],
        'limites': [(limite['titre'], limite['source']) for limite in LIMITES],
        'destination': DESTINATION_USAGE,
        'pied': f"{accession} · {os.path.splitext(fichier)[0]} · émis le {emis.strftime('%d/%m/%Y')} · {numero} · version {version}",
        'lien_texte': f'/api/compte-rendu/{nom}',
    }


LIBELLES_IMPRESSION_CR = {'negatif': 'Négatif', 'positif': 'Positif', 'doute': 'Doute'}


@application.get('/compte-rendu/{nom:path}', response_class=HTMLResponse)
def afficher_compte_rendu(nom: str):
    """Compte rendu mis en page, au format A4 : le navigateur l'enregistre en PDF (bouton ou ?imprimer)."""
    resultat = etat['analyses'].get(nom)
    if resultat is None:
        raise HTTPException(404, "Cette lame n'a pas encore été analysée")
    return HTMLResponse(compte_rendu.rendre(_contexte_compte_rendu(nom, resultat)))


@application.get('/')
def servir_interface():
    return FileResponse(os.path.join(WEB, 'index.html'))


@application.middleware('http')
async def _interface_toujours_revalidee(requete, appel_suivant):
    """L'interface n'est jamais servie depuis un cache perime.

    Sans en-tete Cache-Control, un navigateur garde un fichier statique selon une
    regle heuristique et peut afficher un index.html neuf avec un app.js ancien :
    un bouton present a l'ecran sans le code qui le fait agir. « no-cache » force
    une revalidation par ETag a chaque chargement, qui coute quelques octets.
    """
    reponse = await appel_suivant(requete)
    chemin = requete.url.path
    if chemin == '/' or chemin.startswith('/web/'):
        reponse.headers['Cache-Control'] = 'no-cache'
    return reponse


# --------------------------------------------------------------------------------------
# Demarrage
# --------------------------------------------------------------------------------------

def preparer(dossier_lames, chemin_journal=None, chemin_poids=None):
    """Charge le modele et ouvre le journal. Appele une fois au demarrage."""
    etat['dossier_lames'] = os.path.abspath(dossier_lames)
    etat['dossier_lancement'] = etat['dossier_lames']
    reseau, infos = modele.charger(chemin_poids)
    etat['modele'] = reseau
    etat['infos_modele'] = infos
    etat['empreinte'] = journal.empreinte_modele(infos['chemin'])
    etat['profil'] = configuration.ProfilLaboratoire()
    _appliquer_dossier_surveille()
    etat['ouvertes'] = _charger_ouvertes()
    etat['annotations'] = annotations.Annotations(
        os.path.join(RACINE, 'journal', 'annotations.db'))
    etat['journal'] = journal.Journal(
        chemin_journal or os.path.join(RACINE, 'journal', 'pathos_audit.db'))
    return etat


def main():
    analyseur = argparse.ArgumentParser(description='Serveur local Pathos Pro')
    analyseur.add_argument('--lames', default=os.path.join(RACINE, 'blender_scenes'),
                           help='dossier contenant les lames ou dossiers de tuiles')
    analyseur.add_argument('--port', type=int, default=8000)
    analyseur.add_argument('--hote', default='127.0.0.1',
                           help='127.0.0.1 par défaut : le serveur reste sur la machine')
    arguments = analyseur.parse_args()

    preparer(arguments.lames)
    etat['hote'] = arguments.hote
    infos = etat['infos_modele']
    print(f"Pathos Pro {__version__}")
    print(f"  modèle    {infos['parametres_total']:,} paramètres, "
          f"empreinte {etat['empreinte']}")
    print(f"  conforme  {infos['coherence']['conforme']}")
    print(f"  lames     {etat['dossier_lames']}")
    print(f"  journal   {etat['journal'].chemin}")
    print(f"\n  http://{arguments.hote}:{arguments.port}\n")
    print(f"  {DESTINATION_USAGE}\n")

    import uvicorn
    uvicorn.run(application, host=arguments.hote, port=arguments.port, log_level='warning')


if os.path.isdir(WEB):
    application.mount('/web', StaticFiles(directory=WEB), name='web')

if __name__ == '__main__':
    main()
