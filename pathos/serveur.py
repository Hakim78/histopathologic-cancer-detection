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
import io
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                  # noqa: E402
from fastapi import FastAPI, HTTPException                          # noqa: E402
from fastapi.responses import FileResponse, Response                # noqa: E402
from fastapi.staticfiles import StaticFiles                         # noqa: E402
from PIL import Image                                               # noqa: E402
from pydantic import BaseModel                                      # noqa: E402

from pathos import (DESTINATION_USAGE, __version__, annotations,  # noqa: E402
                    balayage, cas, coloration, configuration, gradcam,
                    inference, journal, lame, lame_entiere, modele,
                    similarite, tuilage)

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web')

application = FastAPI(title='Pathos Pro', version=__version__)

# Etat du serveur. Le modele est charge une seule fois : 0,5 s a chaque requete serait
# insupportable, et rien ne justifie de le recharger.
etat = {
    'dossier_lames': None,
    'modele': None,
    'infos_modele': None,
    'empreinte': None,
    'journal': None,
    'sources': {},          # nom -> SourceLame ouverte
    'analyses': {},         # nom -> resultat de la derniere analyse
    'index': {},            # nom -> Index de similarite de la lame
    'verdict_lame': None,   # reseau ABMIL, ou None s'il n'a pas pu etre charge
    'progression': None,    # avancement de l'analyse en cours, lu sans verrou
    'operateur': None,      # praticien declare a l'ouverture de session
    'profil': None,         # profil du laboratoire : calibration locale
    'annotations': None,    # registre des marques du praticien
    'verrou': threading.Lock(),
}


ETAPES = {
    'attente': "Mise en file",
    'tuilage': "Reperage du tissu",
    'coloration': "Calibration de la coloration",
    'reperage': "Reperage sur toute la lame",
    'examen': "Examen des zones signalees",
    'inference': "Lecture des tuiles",
    'journal': "Ecriture au journal",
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
# affichees a l'ecran, et non releguees dans une documentation que personne n'ouvre.
# Une performance sans son domaine de validite se lit comme une performance universelle.
LIMITES = [
    {
        'titre': "Valide sur ganglion sentinelle, pas sur curage axillaire",
        'detail': ("Un meme modele passe d'un FROC de 0,838 sur CAMELYON16 a 0,744 sur "
                   "des ganglions sentinelles reels, puis a 0,503 sur des curages "
                   "axillaires, pendant que l'AUC de lame ne perd que 4 a 7 points. Sur "
                   "les curages, 9 088 fausses alertes ont ete relevees sur 259 lames "
                   "negatives, soit environ 35 par lame, dues a des remaniements "
                   "post-operatoires absents du jeu d'entrainement."),
        'source': 'Jarkman et al., Cancers 2022;14(21):5424',
        'portee': 'domaine',
    },
    {
        'titre': "Les cellules tumorales isolees sont mal detectees",
        'detail': ("Le seul essai prospectif publie sur ganglion sentinelle mammaire "
                   "donne, pour l'algorithme seul, 100 % de detection sur les "
                   "macrometastases, 95,8 % sur les micrometastases, et 44,4 % sur les "
                   "cellules tumorales isolees. Sur CAMELYON17, tous les participants "
                   "restaient sous 40 % sur cette classe. A retenir : l'accord entre "
                   "pathologistes experts sur cette meme classe n'est que de kappa 0,39 "
                   "a 0,62, et une cellule tumorale isolee classe pN0(i+), sans "
                   "consequence therapeutique documentee."),
        'source': ("van Dooijeweert et al., Nature Cancer 2024;5:1195-1205 ; "
                   "Cserni et al., EWGBSP"),
        'portee': 'sensibilite',
    },
    {
        'titre': "La performance publiee est auto-declaree",
        'detail': ("Les etiquettes du jeu de test de CAMELYON16 sont publiquement "
                   "telechargeables et le classement officiel est ferme depuis novembre "
                   "2016. Aucune verification independante n'est possible, ni pour ce "
                   "modele ni pour aucun de ceux publies depuis. Sur un protocole "
                   "d'evaluation unique, onze modeles de fondation sur seize depassent "
                   "0,98 sur ce jeu et deux atteignent 1,000 : il ne discrimine plus."),
        'source': 'Ehteshami Bejnordi et al., JAMA 2017;318(22):2199-2210',
        'portee': 'evaluation',
    },
    {
        'titre': "L'assistance n'est pas la somme des performances",
        'detail': ("Quand le modele a raison, l'assistance ameliore la performance du "
                   "lecteur (rapport de cotes 4,289). Quand il a tort, elle la degrade "
                   "(rapport de cotes 0,253). Dans l'essai CONFIDENT-B, le pathologiste "
                   "assiste fait moins bien que l'algorithme seul sur les "
                   "micrometastases, 80,0 % contre 95,8 %. C'est pourquoi cet outil "
                   "signale son incertitude au lieu de trancher systematiquement."),
        'source': ('Kiani et al., npj Digital Medicine 2020;3:23 ; '
                   'van Dooijeweert et al., Nature Cancer 2024'),
        'portee': 'usage',
    },
]


# Un ecart-type de 0,0142 ne dit rien a un praticien. Une phrase, si. Le principe est
# repris de nuclei.io (etude de lecture de Stanford), qui remplace ses seuils numeriques
# par un vocabulaire — « I swear », « Very confident », « Likely » — et montre sous
# chaque etiquette les objets concernes.
#
# Les bornes ne sont pas inventees : 0,05 et 0,95 sont celles hors desquelles ce modele
# ne mesure pas l'incertitude, faute qu'elle soit exploitable.
BANDES_CONFIANCE = [
    (0.9999, 'certain', "Le modele en jurerait"),
    (0.999, 'tres_confiant', "Tres confiant"),
    (0.99, 'confiant', "Confiant"),
    (0.95, 'probable', "Probablement positif"),
    (0.50, 'penche_positif', "Penche vers positif"),
    (0.05, 'indecis', "Indecis"),
    (0.00, 'penche_negatif', "Penche vers negatif"),
]


def _bande_confiance(probabilite):
    """Traduit une probabilite en une phrase que le praticien peut utiliser."""
    for seuil, cle, libelle in BANDES_CONFIANCE:
        if probabilite >= seuil:
            return {'cle': cle, 'libelle': libelle}
    return {'cle': 'penche_negatif', 'libelle': "Penche vers negatif"}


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


class RequeteSession(BaseModel):
    operateur: str
    fonction: str = ''


class RequeteProfil(BaseModel):
    laboratoire: str = ''
    site: str = ''
    scanner: str = ''
    coloration: str = 'H&E'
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

def _source(nom):
    """Ouvre la lame si besoin et la garde ouverte. Une lame native coute cher a ouvrir."""
    if nom in etat['sources']:
        return etat['sources'][nom]
    chemin = os.path.join(etat['dossier_lames'], nom)
    if not os.path.exists(chemin):
        raise HTTPException(404, f"Lame « {nom} » introuvable")
    try:
        source = lame.ouvrir(chemin)
    except lame.SourceIntrouvable as erreur:
        raise HTTPException(400, str(erreur))
    etat['sources'][nom] = source
    return source


def _png(tableau):
    tampon = io.BytesIO()
    Image.fromarray(tableau).save(tampon, format='PNG')
    return Response(tampon.getvalue(), media_type='image/png')


# Ce que chaque categorie implique. Formulations volontairement au conditionnel :
# l'outil enonce la consequence connue d'une taille, il ne pose pas de stade. Le stade
# pN est un acte medical, et l'attribuer serait sortir de la destination d'usage.
IMPLICATIONS = {
    'cellules tumorales isolees': (
        'pN0(i+) — classe ganglion negatif. Aucune consequence therapeutique '
        'documentee : la detection de cellules tumorales isolees ne modifie pas la '
        'prise en charge.'),
    'micrometastase': (
        'pN1mi. Pas d\'indication de curage axillaire complementaire, mais le stade '
        'et l\'irradiation changent.'),
    'macrometastase': (
        'pN1a et au-dela. Un curage axillaire complementaire peut etre indique, selon '
        'les criteres de la RCP.'),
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
            'titre': 'Aucune region au-dessus du seuil',
            'detail': "Aucune tuile n'atteint 0,50. L'absence de signal n'est pas un "
                      "diagnostic : la lame reste a valider.",
            'implication': None,
        }

    if source.microns_par_pixel is None:
        return {
            'etat': 'echelle_inconnue',
            'titre': 'Echelle inconnue',
            'detail': f"{len(regions)} region(s) detectee(s), mais le fichier ne porte "
                      "aucune resolution physique. Aucune categorie de stadification ne "
                      "peut etre etablie : les seuils de 0,2 mm et 2 mm sont "
                      "inapplicables.",
            'implication': None,
        }

    principale = regions[0]        # deja triee par taille decroissante
    return {
        'etat': 'mesuree',
        'titre': f"{principale['taille_mm']:.2f} mm".replace('.', ','),
        'categorie': principale['categorie'],
        'detail': (f"Lesion la plus etendue sur {len(regions)} region(s). "
                   f"{principale['tuiles']} tuiles contigues."),
        'implication': IMPLICATIONS.get(principale['categorie']),
        'a_relire': principale['a_relire'],
    }


def _categorie(cote_px, microns_par_pixel):
    """Traduit une taille en categorie de stadification.

    C'est la seule traduction qui interesse un pathologiste : les seuils 0,2 mm et 2 mm
    decident du stade pN et de la conduite a tenir. Un score de probabilite ne dit rien.

    Sans echelle physique connue, on ne peut pas conclure — et on le dit plutot que
    d'inventer une correspondance.
    """
    if not microns_par_pixel:
        return {'taille_mm': None, 'categorie': 'echelle inconnue',
                'note': "Aucune resolution physique dans le fichier : "
                        "la taille ne peut pas etre etablie."}
    taille_mm = cote_px * microns_par_pixel / 1000.0
    if taille_mm <= 0.2:
        categorie = 'cellules tumorales isolees'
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
    # deviendrait illisible — ce qui s'est effectivement produit.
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
        if os.path.isdir(chemin) or nom.lower().endswith(lame.EXTENSIONS_LAME):
            entrees.append({
                'nom': nom,
                'type': 'dossier' if os.path.isdir(chemin) else 'lame',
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


@application.get('/api/vignette/{nom:path}')
def servir_vignette(nom: str, cote: int = 1024):
    return _png(_source(nom).vignette(cote))


@application.get('/api/region/{nom:path}')
def servir_region(nom: str, x: int, y: int, largeur: int, hauteur: int, sortie: int = 0):
    """Region de lame, eventuellement reechantillonnee pour l'affichage."""
    source = _source(nom)
    largeur = max(1, min(largeur, source.largeur))
    hauteur = max(1, min(hauteur, source.hauteur))
    tableau = source.region(x, y, largeur, hauteur)
    if sortie and sortie != largeur:
        tableau = np.array(Image.fromarray(tableau).resize(
            (sortie, max(1, int(sortie * hauteur / largeur))), Image.BILINEAR))
    return _png(tableau)


@application.post('/api/analyser')
def analyser(requete: RequeteAnalyse):
    """Lance la chaine complete sur une lame et journalise le resultat."""
    if etat['modele'] is None:
        raise HTTPException(503, "Modele non charge")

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
            rapport_tuilage.alertes.append(f"Normalisation non appliquee : {erreur}")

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
        else:
            # L'etape est publiee AVANT l'appel : sinon le libelle precedent reste
            # affiche jusqu'au premier rappel.
            _avancer('inference', 0, len(tuiles))
            predictions, rapport_inference = inference.analyser_lame(
                source, tuiles, moteur, reference=reference,
                tta=requete.tta, incertitude=requete.incertitude,
                lot_images=16,
                rappel=lambda faites, total: _avancer('inference', faites, total))

        _avancer('journal', len(tuiles), len(tuiles))
        analyse_id = etat['journal'].enregistrer_analyse(
            source, rapport_tuilage, rapport_inference, predictions, tuiles,
            empreinte_modele=etat['empreinte'], version_logiciel=__version__,
            coloration=infos_coloration, operateur=etat['operateur'])

        # Index de similarite construit sur la lame analysee. Ses etiquettes sont des
        # PREDICTIONS : elles montrent la coherence interne du modele, elles ne valident
        # rien. La provenance est portee par chaque voisin et affichee a l'ecran.
        try:
            etat['index'][requete.lame] = similarite.construire_depuis_lame(
                etat['modele'], source, tuiles, predictions, requete.lame)
        except Exception:
            etat['index'].pop(requete.lame, None)

    regions = _regrouper(predictions, tuiles, source)
    resultat = {
        'analyse_id': analyse_id,
        'lame': requete.lame,
        'tuilage': rapport_tuilage.resume(),
        'inference': rapport_inference.resume(),
        'coloration': infos_coloration,
        'balayage': rapport_balayage.resume() if rapport_balayage else None,
        'regions': [dict(r, densite=annotations.densite_par_surface(
            1, r.get('tuiles', 1), requete.cote, source.microns_par_pixel))
            for r in regions],
        'conclusion': _conclusion(regions, source),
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
    image = source.region(x, y, cote, cote)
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
        raise HTTPException(503, "Modele non charge")
    source = _source(nom)
    image = source.region(x, y, cote, cote)
    tenseur = inference._en_tenseur([image])
    with etat['verrou']:
        _, _, superposee = gradcam.expliquer(etat['modele'], image, tenseur,
                                             avec_contrefactuel=False)
    return _png(superposee)


@application.get('/api/expliquer/{nom:path}')
def expliquer_tuile(nom: str, x: int, y: int, cote: int = 96):
    """Mesures d'explicabilite d'une tuile : attention centrale et test contrefactuel."""
    if etat['modele'] is None:
        raise HTTPException(503, "Modele non charge")
    source = _source(nom)
    image = source.region(x, y, cote, cote)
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
        raise HTTPException(404, "Cette lame n'a pas encore ete analysee")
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


@application.get('/api/journal')
def lire_journal():
    return etat['journal'].statistiques()


# --------------------------------------------------------------------------------------
# Etiquette physique de la lame
# --------------------------------------------------------------------------------------

# Un fichier de scanner ne contient pas que du tissu : il embarque la photo de
# l'ETIQUETTE de la lame de verre, souvent avec son code-barres ou son QR, et une vue
# MACRO du montage. Les visionneuses professionnelles les affichent, et pour une raison
# de fond : l'etiquette est ce qui rattache l'image au morceau de verre reste au
# laboratoire, seule piece legalement primaire dans la plupart des juridictions.
#
# C'est aussi la ou se cachent les mentions manuscrites identifiantes. L'affichage est
# donc explicite et jamais automatique.
LIBELLES_ASSOCIEES = {
    'label': "Etiquette de la lame",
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
            "L'etiquette peut porter des mentions manuscrites identifiantes. Elle "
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
        raise HTTPException(400, "Le nom du praticien est requis pour tracer les decisions.")
    fonction = requete.fonction.strip()
    etat['operateur'] = f"{nom} ({fonction})" if fonction else nom
    return {'operateur': etat['operateur']}


@application.get('/api/accueil')
def lire_accueil():
    """Ce qu'il faut savoir avant d'ouvrir la premiere lame."""
    dossiers = cas.recenser(etat['dossier_lames'])
    resumes = [d.resume() for d in dossiers]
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
    l'operateur — les nomenclatures de laboratoire ne coincident pas toujours avec un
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
                'raison': "Aucun code lisible sur l'etiquette."}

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
    try:
        etat['profil'].enregistrer(requete.model_dump(), operateur=etat['operateur'])
    except ValueError as erreur:
        raise HTTPException(400, str(erreur))
    return etat['profil'].resume()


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
    return {'cas': [c.resume() for c in cas.recenser(etat['dossier_lames'])]}


@application.get('/api/cas/{identifiant}')
def decrire_cas(identifiant: str):
    for dossier in cas.recenser(etat['dossier_lames']):
        if dossier.identifiant == identifiant:
            detail = dossier.detail()
            # Une lame deja analysee doit se voir dans l'arborescence, sinon on la
            # rouvre sans le savoir.
            for prelevement in detail['arborescence']:
                for feuille in prelevement['lames']:
                    reference = os.path.join(identifiant, feuille['fichier'])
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
# se DEDUIT de l'etat reel du journal, il n'est jamais saisi a la main.
STATUTS = {
    'a_lire': "A lire",
    'en_cours': "Analysee, non validee",
    'signe': "Validee",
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
    source = _source(nom)
    chemin = lame_entiere.chemin_representations(source.chemin)
    if chemin is None:
        return lame_entiere.resume_indisponible(
            "Aucun fichier de representations UNI a cote de la lame. Attendu : "
            f"{os.path.splitext(os.path.basename(source.chemin))[0]}_uni.npy "
            "(ou .npz). Les representations peuvent etre calculees en amont sur une "
            "machine equipee, UNI etant sous licence et non redistribuable.")

    try:
        representations = lame_entiere.charger_representations(chemin)
        resultat = _reseau_verdict().predire(representations)
    except (ValueError, FileNotFoundError) as erreur:
        return lame_entiere.resume_indisponible(str(erreur))

    resultat['disponible'] = True
    resultat['representations'] = os.path.basename(chemin)
    resultat['decisives'] = _reseau_verdict().tuiles_decisives(resultat)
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
        f"Empreinte du modele  {etat['empreinte']}",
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
        f"  Tuiles examinees        {tuilage_['tuiles_examinees']}",
        f"  Tuiles porteuses        {tuilage_['tuiles_retenues']}",
        f"  Couverture tissulaire   {tuilage_['couverture_tissulaire']:.1%}",
        f"  Tuiles floues           {tuilage_['tuiles_floues']}",
        f"  Signalees a relire      {inference_.get('a_relire', '—')}",
        f"  Regions retenues        {len(resultat['regions'])}",
    ]

    alertes = tuilage_.get('alertes') or []
    if alertes:
        lignes += ['', 'ALERTES', '-' * 74]
        lignes += [f"  - {alerte}" for alerte in alertes]

    marques = etat['annotations'].resume(nom)
    if marques['total']:
        lignes += ['', 'ANNOTATIONS DU PRATICIEN', '-' * 74]
        for marque in marques['annotations']:
            detail = f" — {marque['texte']}" if marque['texte'] else ''
            mesure = (f" — {marque['mesure_um']:.0f} µm"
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
        raise HTTPException(404, "Cette lame n'a pas encore ete analysee")
    texte = _lignes_compte_rendu(nom, resultat)
    fichier = f"compte_rendu_{os.path.splitext(nom)[0].replace(os.sep, '_')}.txt"
    return Response(texte, media_type='text/plain; charset=utf-8',
                    headers={'Content-Disposition': f'attachment; filename="{fichier}"'})


@application.get('/')
def servir_interface():
    return FileResponse(os.path.join(WEB, 'index.html'))


# --------------------------------------------------------------------------------------
# Demarrage
# --------------------------------------------------------------------------------------

def preparer(dossier_lames, chemin_journal=None, chemin_poids=None):
    """Charge le modele et ouvre le journal. Appele une fois au demarrage."""
    etat['dossier_lames'] = os.path.abspath(dossier_lames)
    reseau, infos = modele.charger(chemin_poids)
    etat['modele'] = reseau
    etat['infos_modele'] = infos
    etat['empreinte'] = journal.empreinte_modele(infos['chemin'])
    etat['profil'] = configuration.ProfilLaboratoire()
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
                           help='127.0.0.1 par defaut : le serveur reste sur la machine')
    arguments = analyseur.parse_args()

    preparer(arguments.lames)
    infos = etat['infos_modele']
    print(f"Pathos Pro {__version__}")
    print(f"  modele    {infos['parametres_total']:,} parametres, "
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
