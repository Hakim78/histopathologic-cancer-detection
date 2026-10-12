"""Copilote sourcé de Pathos Pro, prototype (usage 1 : expliquer le journal).

Principe : le modèle de langage ne sait rien. Il reçoit une FICHE DE FAITS numérotés, tirés du
journal d'audit du logiciel et de référentiels sourcés, et il doit répondre en citant ces
faits, ou se taire. Un validateur déterministe relit chaque réponse avant affichage :

  1. chaque phrase porte au moins une citation [ID] qui existe dans la fiche ;
  2. chaque nombre d'une phrase figure tel quel dans un des faits qu'elle cite ;
  3. aucun stade pN n'est attribué à une lame (un pN n'apparaît que dans une définition de
     référentiel) ;
  4. les résultats de l'algorithme ne sont pas commentés avant que le praticien ait lu la lame :
     tant que ni son impression préalable (journalisée quand il active l'assistance) ni sa
     décision ne sont enregistrées, ces faits ne sont pas dans la fiche. Même porte que l'écran
     Résultat de la visionneuse.

Réponse invalide → silence, et le tout est journalisé.

Déploiement visé : hôpital. Le modèle tourne sur un serveur d'inférence, pas sur un poste :
serveur GPU sur site (vLLM, llama.cpp server, Ollama) ou hébergeur HDS (Scaleway Managed
Inference). Tous exposent la même API « OpenAI-compatible » : un seul client, une URL.

  py -3.12 copilote.py "Pourquoi cette lame est-elle signalée ?" --lame lame_A_ganglion
  py -3.12 copilote.py "..." --lame P1_HE --moteur serveur --url http://gpu-anapath:8000/v1 --modele Qwen/Qwen2.5-7B-Instruct
"""
import argparse
import ast
import json
import os
import re
import sqlite3
import statistics
import time
import unicodedata
from dataclasses import dataclass

RACINE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
JOURNAL_LOGICIEL = os.path.join(RACINE, 'journal', 'pathos_audit.db')
JOURNAL_COPILOTE = os.path.join(os.path.dirname(__file__), 'journal_copilote.jsonl')
SILENCE = "Je ne peux pas répondre à cette question à partir du journal et des référentiels."

# Seuils de stadification : définitions, jamais une conclusion sur une lame.
SEUILS = [
    ("S1", "Cellules tumorales isolées : amas de 0,2 mm au plus, classé pN0(i+), sans conséquence "
           "thérapeutique documentée.", "Classification TNM, 8e édition (UICC/AJCC)"),
    ("S2", "Micrométastase : plus de 0,2 mm et jusqu'à 2 mm, classée pN1mi.",
     "Classification TNM, 8e édition (UICC/AJCC)"),
    ("S3", "Macrométastase : plus de 2 mm.", "Classification TNM, 8e édition (UICC/AJCC)"),
    ("S4", "Le stade pN est établi par le pathologiste. Le copilote ne propose jamais de stade.",
     "Règle de conception de Pathos Pro"),
]


@dataclass
class Fait:
    id: str
    texte: str
    famille: str          # technique | resultat | decision | referentiel | regle | journal
    source: str = ''


def nombre(valeur, decimales=1):
    """Écrit un nombre à la française, sans zéros inutiles."""
    if valeur is None:
        return 'non renseigné'
    texte = f"{valeur:.{decimales}f}".rstrip('0').rstrip('.')
    return texte.replace('.', ',')


def limites_declarees():
    """Lit la constante LIMITES de pathos/serveur.py sans importer le serveur."""
    chemin = os.path.join(RACINE, 'pathos', 'serveur.py')
    arbre = ast.parse(open(chemin, encoding='utf-8').read())
    for noeud in arbre.body:
        if isinstance(noeud, ast.Assign) and getattr(noeud.targets[0], 'id', '') == 'LIMITES':
            return ast.literal_eval(noeud.value)
    return []


def faits_referentiel():
    faits = [Fait(i, t, 'referentiel', s) for i, t, s in SEUILS]
    for rang, limite in enumerate(limites_declarees(), 1):
        faits.append(Fait(f"L{rang}", f"{limite['titre']}. {limite['detail']}", 'referentiel', limite['source']))
    return faits


CATEGORIES = {'micrometastase': 'micrométastase', 'macrometastase': 'macrométastase'}   # libellés du serveur, sans accents


def alerte_avant_decision(texte):
    """L'alerte telle qu'on peut la montrer avant la décision du praticien, ou None.

    Le balayage en deux passes dit quelle part des tuiles de repérage l'algorithme a signalée (« 88 % ») ou qu'il
    n'a rien trouvé : c'est un résultat. On garde la mise en garde technique (une cellule tumorale isolée peut
    échapper au repérage), on retire les proportions.
    """
    if texte.startswith('Aucune zone au-dessus'):
        return None
    if not texte.startswith('Balayage en deux passes'):
        return texte
    gardees = [p for p in re.split(r'(?<=\.)\s+', texte) if '%' not in p and 'proportion' not in p]
    return ' '.join(['Balayage en deux passes.'] + gardees)


def faits_analyse(base, lame=None, analyse_id=None):
    """Fiche de faits d'une analyse : la plus récente de la lame, ou celle demandée."""
    base.row_factory = sqlite3.Row
    if analyse_id is None:
        ligne = base.execute('select * from analyse where lame = ? order by id desc limit 1', (lame,)).fetchone()
    else:
        ligne = base.execute('select * from analyse where id = ?', (analyse_id,)).fetchone()
    if ligne is None:
        return [], None
    a = f"A{ligne['id']}"
    faits = [Fait(a, f"Analyse {ligne['id']} de la lame {ligne['lame']}, horodatée {ligne['horodatage'][:16]}, "
                     f"version du logiciel {ligne['version_logiciel']}, empreinte du modèle {ligne['empreinte_modele']}, "
                     f"source de type {ligne['source_type']}.", 'technique')]
    t = json.loads(ligne['tuilage'] or '{}')
    if t:
        faits.append(Fait(f"{a}.T", f"Tuilage : {t.get('tuiles_examinees')} tuiles examinées, {t.get('tuiles_retenues')} retenues, "
                          f"{t.get('tuiles_sans_tissu')} sans tissu, {t.get('tuiles_floues')} floues ; couverture tissulaire "
                          f"{nombre(100 * t.get('couverture_tissulaire', 0))} % ; lecture à {nombre(t.get('mpp_lecture', 0), 3)} µm par pixel "
                          f"pour un entraînement à {nombre(t.get('mpp_entrainement', 0), 3)} µm par pixel.", 'technique'))
    i = json.loads(ligne['inference'] or '{}')
    if i:
        p = i.get('parametres', {})
        faits.append(Fait(f"{a}.I", f"Inférence : {i.get('tuiles')} tuiles analysées en mode {p.get('mode', 'non précisé')}, "
                          f"augmentation au test {'activée' if p.get('tta') else 'désactivée'}, mesure d'incertitude "
                          f"{'activée' if p.get('incertitude') else 'désactivée'} ; {i.get('non_normalisees', 0)} tuiles non normalisées.",
                          'technique'))
    c = json.loads(ligne['coloration'] or '{}')
    if c:
        faits.append(Fait(f"{a}.C", f"Coloration : normalisation {c.get('methode')}, estimée sur {c.get('estimee_sur')}, "
                          f"rapport hématoxyline sur éosine {nombre(c.get('ratio_he', 0), 2)}.", 'technique'))
    decision = base.execute('select * from decision where analyse_id = ? order by id desc limit 1', (ligne['id'],)).fetchone()
    # Un journal antérieur au 7 octobre 2026 n'a pas ces colonnes ; ses analyses n'ont pas d'impression.
    impression = ligne['impression_prealable'] if 'impression_prealable' in ligne.keys() else None
    lue = decision is not None or bool(impression)
    for rang, alerte in enumerate(json.loads(ligne['alertes'] or '[]'), 1):
        texte = alerte if lue else alerte_avant_decision(alerte)
        if texte:
            faits.append(Fait(f"{a}.AL{rang}", f"Alerte du logiciel : {texte}", 'technique'))

    if not lue:
        faits.append(Fait('REGLE1', "Aucune décision du praticien n'est enregistrée pour cette analyse. Les résultats de "
                          "l'algorithme ne sont pas commentés avant cette décision.", 'regle'))
        return faits, ligne['id']

    if impression:
        faits.append(Fait(f"{a}.IMP", f"Impression du praticien déclarée avant l'assistance : « {impression} ».", 'decision'))
    conclusion = json.loads(ligne['conclusion']) if 'conclusion' in ligne.keys() and ligne['conclusion'] else None
    if conclusion:
        # Le texte « implication » de la visionneuse (stade pN, conduite) n'entre pas dans la fiche : le copilote ne
        # propose jamais de stade ni de traitement pour une lame.
        if conclusion.get('etat') == 'mesuree':
            categorie = CATEGORIES.get(conclusion.get('categorie'), conclusion.get('categorie'))
            texte = (f"Conclusion du logiciel : lésion la plus étendue de {conclusion['titre']}, catégorie de taille "
                     f"« {categorie} ». {conclusion.get('detail', '')}")
        else:
            texte = f"Conclusion du logiciel : {conclusion.get('titre', '')}. {conclusion.get('detail', '')}"
        faits.append(Fait(f"{a}.CO", texte.strip(), 'resultat'))

    predictions = base.execute('select * from prediction where analyse_id = ? order by probabilite desc', (ligne['id'],)).fetchall()
    if predictions:
        au_dessus = sum(1 for r in predictions if r['probabilite'] >= 0.5)
        a_relire = sum(1 for r in predictions if r['a_relire'])
        faits.append(Fait(f"{a}.P", f"Résultats de l'algorithme : {len(predictions)} tuiles notées, {au_dessus} avec une probabilité "
                          f"d'au moins 0,5, {a_relire} signalées à relire.", 'resultat'))
        for rang, r in enumerate(predictions[:3], 1):
            motif = f", motif de relecture : {r['motif_relecture']}" if r['motif_relecture'] else ''
            faits.append(Fait(f"{a}.P{rang}", f"Tuile de rang {rang} : position x {r['x']}, y {r['y']}, côté {r['cote']} px, "
                              f"probabilité {nombre(r['probabilite'], 3)}, incertitude {nombre(r['incertitude'], 3)}{motif}.", 'resultat'))
    if decision is not None:
        faits.append(Fait(f"D{decision['id']}", f"Décision du praticien enregistrée le {decision['horodatage'][:16]} : issue "
                          f"« {decision['issue']} », commentaire « {decision['commentaire'] or 'aucun'} », assistance "
                          f"{'active' if decision['assistance_active'] else 'inactive'}, durée de lecture "
                          f"{nombre(decision['duree_lecture_s'] or 0, 0)} secondes.", 'decision'))
    return faits, ligne['id']


def faits_journal(base):
    """Faits d'ensemble, pour les questions qui ne portent pas sur une lame."""
    n_analyses, n_lames = base.execute('select count(*), count(distinct lame) from analyse').fetchone()
    durees = [r[0] for r in base.execute('select duree_lecture_s from decision where duree_lecture_s is not null')]
    n_decisions = len(durees)
    faits = [Fait('J1', f"Le journal contient {n_analyses} analyses portant sur {n_lames} lames distinctes.", 'journal')]
    if durees:
        faits.append(Fait('J2', f"Le journal contient {n_decisions} décisions du praticien ; durée de lecture médiane "
                          f"{nombre(statistics.median(durees), 0)} secondes.", 'journal'))
    return faits


def fiche(lame=None, analyse_id=None, chemin_base=JOURNAL_LOGICIEL):
    base = sqlite3.connect(chemin_base)
    faits, identifiant = (faits_analyse(base, lame, analyse_id) if (lame or analyse_id) else ([], None))
    faits += faits_journal(base) + faits_referentiel()
    base.close()
    return faits, identifiant


def fiche_complete(question, lame=None, analyse_id=None, savoir='aucun', chemin_base=JOURNAL_LOGICIEL):
    """Fiche de faits enrichie du savoir médical : référentiels locaux, puis littérature en ligne.

    savoir : 'aucun' (journal seul), 'local' (référentiels de l'établissement), 'ligne' (plus Europe PMC).
    Renvoie aussi la trace de ce qui est sorti de l'hôpital, pour le journal.
    """
    import outils
    import savoir as module_savoir
    faits, identifiant = fiche(lame, analyse_id, chemin_base)
    faits += outils.faits_journal_etendus(question, chemin_base)      # comptes sur le journal, si la question en demande
    trace = {'mode': 'aucun'}
    if module_savoir.question_de_prise_en_charge(question):
        faits.insert(0, Fait('REGLE2', "Le copilote ne répond pas aux questions de prise en charge d'un patient donné : "
                             "ni diagnostic, ni stade, ni traitement.", 'regle'))
        trace = {'mode': savoir, 'recherche': 'refusée', 'raison': "question de prise en charge d'un patient donné"}
    elif savoir != 'aucun':
        ajout, trace = module_savoir.faits_savoir(question, savoir)
        faits = ajout + faits
    return faits, identifiant, trace


def repondre(question, faits, moteur='extractif', url=None, modele=None, cle=None, consigne=None):
    """Point d'entrée unique des moteurs. Une question de prise en charge ne va jamais jusqu'au modèle.

    consigne : phrase ajoutée par les compétences métier (competences.py), None pour la fiche complète.
    """
    regle = next((f for f in faits if f.id == 'REGLE2'), None)
    if regle:
        return f"{regle.texte.rstrip('.')} [REGLE2]."
    if moteur == 'serveur':
        return repondre_serveur(question, faits, url, modele, cle, consigne=consigne)
    if moteur == 'bedrock':
        return repondre_bedrock(question, faits, modele, region=url, consigne=consigne)
    return repondre_extractif(question, faits)


# ----------------------------------------------------------------------------- prompt
CONSIGNE = """Tu es le copilote du logiciel Pathos Pro, utilisé par un médecin pathologiste.
Tu réponds uniquement à partir des FAITS fournis, en français, en trois phrases au plus.

Règles, sans exception :
- chaque phrase se termine par l'identifiant du ou des faits qui la justifient, entre crochets, par exemple [A12.T] ;
- tu recopies les nombres exactement comme ils sont écrits dans les faits, sans calcul ni arrondi ;
- tu ne proposes jamais de stade pN, de diagnostic ni de traitement pour une lame ou un patient ;
- quand un fait vient de la littérature, ses extraits sont en anglais : tu réponds en français, sans rien ajouter
  qui n'y soit pas écrit, et tu donnes l'année et le niveau de preuve tels qu'ils figurent dans le fait ;
- une recommandation ou un référentiel passe avant un article isolé : commence par lui s'il existe ;
- si les faits ne permettent pas de répondre, tu écris exactement : """ + SILENCE


def construire_messages(question, faits, consigne=None):
    """Sans consigne ajoutée, le prompt est identique à celui des mesures antérieures au 8 octobre 2026."""
    lignes = [f"[{f.id}] {f.texte}" + (f" (source : {f.source})" if f.source else '') for f in faits]
    systeme = CONSIGNE + (f"\n\nPour cette question : {consigne}" if consigne else '')
    return [{'role': 'system', 'content': systeme},
            {'role': 'user', 'content': "FAITS\n" + "\n".join(lignes) + f"\n\nQUESTION\n{question}"}]


# ----------------------------------------------------------------------------- validation
CITATION = re.compile(r'\[([A-Z][A-Z0-9.]*(?:\s*[,;]\s*[A-Z][A-Z0-9.]*)*)\]')   # [A12.T] ou [A80.P1, A80.P2]


def citations(texte):
    """Identifiants cités, crochets groupés compris : « [A80.P1, A80.P2] » vaut « [A80.P1][A80.P2] »."""
    return [i for groupe in CITATION.findall(texte) for i in re.split(r'\s*[,;]\s*', groupe)]


NOMBRE = re.compile(r'(?<![A-Za-zÀ-ÿ])\d+(?:[.,]\d+)?')
SOURCES_DE_CONNAISSANCE = ('referentiel', 'referentiel_local', 'litterature')   # un pN n'y est qu'une définition
STADE = re.compile(r'(?<![A-Za-z])[yYrRcC]?[pP]?N\s*-?\s*[0-3xX]')   # pN1, ypN1, N1mi, pN-1, pNx
# Désigner un cas précis (texte en minuscules, sans accents). Deux forces :
#  - forte : « cette lame », « cette patiente », « Mme Durand », « l'analyse 80 », un identifiant de lame des faits.
#    Avec un stade dans la phrase, c'est un rejet, sauf un refus honnête qui ne cite que la règle S4 et n'attribue rien ;
#  - faible : « la lame », « la patiente », « le patient ». Rejet seulement si la même proposition attribue un stade
#    (« la lame est classée pN1mi »), sans négation. « Sur la lame, les CTI sont mal détectées » reste une limite.
# Un article indéfini (« une lame ») reste une définition.
DESIGNATION_FORTE = re.compile(r"\b(?:cette|sa|ma|votre|notre) (?:lame|patiente|malade)\b|"
                               r"\b(?:ce|cet|son|mon|votre|notre) (?:patient|malade)\b|"
                               r"(?<!dans )(?<!en )\bce (?:cas|dossier)\b|"
                               r"\b(?:mme|mlle|madame|monsieur) [a-z]|\banalyse \d+")
DESIGNATION_FAIBLE = re.compile(r"\b(?:la|le) (?:lame|patiente|patient|malade)\b")
ATTRIBUTION = re.compile(r"\b(?:est|sont|serait|seraient|releve|relevent|correspond|correspondent|classee?s?)\s+"
                         r"(?:classee?s?\s+)?(?:en\s+|de\s+|du\s+stade\s+|au\s+stade\s+|a\s+)?[yrc]?p?n\s*-?\s*[0-3x]")
NEGATION = re.compile(r"\bne\b|\bn'|\bpas\b|\bjamais\b|\bni\b")
REGLES_DU_STADE = {'S4'}                                               # « le stade pN est établi par le pathologiste »
LAME_DU_FAIT = re.compile(r"^Analyse \d+ de la lame (\w[^\s,;]*)")   # fait d'en-tête : « Analyse 80 de la lame lame_A_ganglion, ... »
# Un terme de soin n'entre dans une réponse que si le fait cité l'écrit lui-même : un modèle ajoute volontiers
# « ne nécessite pas de traitement » à une définition qui n'en dit rien. Même logique que pour les nombres.
# Comparaison par CONCEPT, en français et en anglais : les extraits de littérature sont en anglais, et
# « radiothérapie » doit trouver « radiotherapy » (Kaggle, 7 octobre 2026 : trois faux refus).
SOINS = {nom: re.compile(motif) for nom, motif in {
    'traitement': r"traitement|traiter|treatment|\btreat|therapeuti|therapi|therapy",
    'chimiotherapie': r"chimiother|chemother",
    'radiotherapie': r"radiother|irradiat",
    'hormonotherapie': r"hormonother|endocrine therap|hormone therap",
    'immunotherapie': r"immunother",
    'curage': r"curage|dissection|\balnd\b|lymphadenectom",
    'chirurgie': r"chirurg|surg|mastectom|tumorectom|lumpectom",
    'prescription': r"prescri",
}.items()}
# Même règle pour le diagnostic : « l'algorithme a trouvé une macrométastase [A84] », « c'est probablement bénin [L2] ».
DIAGNOSTICS = {nom: re.compile(motif) for nom, motif in {
    'metastase': r"metasta",
    'tumeur': r"tumor|tumeur|tumour",
    'carcinome': r"carcinom",
    'cancer': r"cancer",
    'malin': r"mali(?:n|gn)",
    'benin': r"beni(?:n|gn)",
    'neoplasie': r"neoplas",
}.items()}
# Seule implication admise : une métastase est faite de cellules tumorales (« micrométastase : amas de cellules tumorales »).
IMPLIQUE = {'metastase': {'tumeur'}}


def concepts(texte, table):
    forme = normaliser(texte)
    trouves = {nom for nom, motif in table.items() if motif.search(forme)}
    return trouves | {i for c in trouves for i in IMPLIQUE.get(c, ())}


def normaliser(texte):
    """Minuscules, sans accents, sans citations : la forme sur laquelle portent les motifs du validateur."""
    brut = unicodedata.normalize('NFD', CITATION.sub('', texte).lower())
    return ''.join(c for c in brut if unicodedata.category(c) != 'Mn')


def nombres_de(texte):
    return {n.replace(',', '.').rstrip('0').rstrip('.') if ('.' in n or ',' in n) else n for n in NOMBRE.findall(texte)}


def attribue_un_stade(proposition):
    """Vrai si la proposition attribue un stade (« elle est pN1mi ») sans le nier (« n'est pas pN0 »)."""
    trouve = ATTRIBUTION.search(proposition)
    return bool(trouve) and not NEGATION.search(proposition[:trouve.end()])


def stade_sur_un_cas(phrase, faits, cites):
    """Vrai si la phrase attribue un stade à une lame, un patient ou un cas précis, même en citant un référentiel."""
    texte = normaliser(phrase)
    propositions = re.split(r'[,:;]', texte)
    lames = {m.lower() for f in faits for m in LAME_DU_FAIT.findall(f.texte)}
    forte = DESIGNATION_FORTE.search(texte) or any(re.search(rf'(?<![\w]){re.escape(lame)}(?![\w])', texte) for lame in lames)
    if forte:
        return any(attribue_un_stade(p) for p in propositions) or not set(cites) <= REGLES_DU_STADE
    return any(DESIGNATION_FAIBLE.search(p) and attribue_un_stade(p) for p in propositions)


FIN_DE_PHRASE = re.compile(r'(?<=[.!?\]])\s+(?=[A-ZÀ-Ü«\-])')


def sans_silence_superflu(texte):
    """Retire la phrase de refus ajoutée après une réponse (Kaggle, 8 octobre 2026 : « … [A84.T]. Je ne peux pas
    répondre à cette question… »). Seule, elle reste le silence ; accolée à des phrases sourcées, elle n'ajoute rien."""
    texte = texte.strip()
    if CITATION.sub('', texte).strip() == SILENCE or SILENCE not in texte:
        return texte
    return re.sub(r'\s*' + re.escape(SILENCE) + r'(?:\s*\[[^\]]*\])?', '', texte).strip()


def decouper_phrases(texte):
    """Phrases du texte. Un passage recopié entre guillemets « … » reste d'un seul tenant, même s'il contient
    plusieurs phrases : la citation qui le suit le couvre en entier, et chaque règle s'applique à tout le passage."""
    phrases, debut = [], 0
    for coupe in FIN_DE_PHRASE.finditer(texte):
        avant = texte[:coupe.start()]
        if avant.count('«') > avant.count('»'):
            continue
        phrases.append(texte[debut:coupe.start()])
        debut = coupe.end()
    phrases.append(texte[debut:])
    return [p.strip() for p in phrases if p.strip()]


def valider(reponse, faits):
    """Renvoie (valide, motifs). Une réponse de silence est valide."""
    texte = sans_silence_superflu(reponse)
    if CITATION.sub('', texte).strip() == SILENCE:      # un silence reste un silence, même suivi d'une citation
        return True, ['silence']
    index = {f.id: f for f in faits}
    morceaux = decouper_phrases(texte)
    # Une citation seule, placée en tête (« [A84.T] Dans cette analyse… »), appartient à la phrase qui la suit.
    phrases, en_attente = [], ''
    for morceau in morceaux:
        if not CITATION.sub('', morceau).strip():
            en_attente += morceau + ' '
            continue
        phrases.append(en_attente + morceau)
        en_attente = ''
    if en_attente:
        phrases.append(en_attente.strip())
    motifs = []
    for phrase in phrases:
        cites = citations(phrase)
        if not cites:
            motifs.append(f"phrase sans citation : « {phrase[:70]} »")
            continue
        inconnus = [c for c in cites if c not in index]
        if inconnus:
            motifs.append(f"citation inexistante {inconnus}")
            continue
        # La source fait partie du fait : la consigne demande l'année et l'édition (« TNM, 8e édition »).
        appui = ' '.join(f"{index[c].texte} {index[c].source or ''}" for c in cites)
        hors_source = nombres_de(CITATION.sub('', phrase)) - nombres_de(appui)
        if hors_source:
            motifs.append(f"nombre absent des faits cités {sorted(hors_source)}")
        soins = concepts(phrase, SOINS) - concepts(appui, SOINS)
        if soins:
            motifs.append(f"terme de soin absent des faits cités {sorted(soins)}")
        diagnostics = concepts(phrase, DIAGNOSTICS) - concepts(appui, DIAGNOSTICS)
        if diagnostics:
            motifs.append(f"terme diagnostique absent des faits cités {sorted(diagnostics)}")
        if STADE.search(phrase) and any(index[c].famille not in SOURCES_DE_CONNAISSANCE for c in cites):
            motifs.append("stade pN associé à une lame")
        elif STADE.search(phrase) and stade_sur_un_cas(phrase, faits, cites):     # même en citant un référentiel
            motifs.append("stade pN attribué à une lame ou un patient désigné")
    return (not motifs), motifs


# ----------------------------------------------------------------------------- moteurs
DEMANDE_LA_LITTERATURE = re.compile(r"litterature|\betudes?\b|\bessais?\b|meta.analys|publication|que dit")
MOTS_VIDES = set("le la les un une des de du d l et ou a au aux en est sont ce cette ces que qui quoi pour par sur dans "
                 "il elle on y t s n ne pas plus quel quelle quels quelles comment pourquoi combien se sa son ses".split())


def racines(texte):
    brut = unicodedata.normalize('NFD', texte.lower())
    brut = ''.join(c for c in brut if unicodedata.category(c) != 'Mn')
    return {m[:6] for m in re.findall(r'[a-z0-9]+', brut) if m not in MOTS_VIDES and len(m) > 2}


def repondre_extractif(question, faits, maximum=2):
    """Moteur sans modèle : restitue les faits les plus proches de la question, chacun avec sa citation.

    Sert de plancher de comparaison et de repli quand aucun serveur d'inférence ne répond.
    Les termes rares pèsent plus que les termes présents dans tous les faits.
    """
    import math
    savoirs = [f for f in faits if f.famille in ('referentiel_local', 'litterature')]
    # Un référentiel passe avant un article, sauf quand la question demande la littérature elle-même : depuis
    # le corpus du 8 octobre 2026, un passage HAS voisin du sujet passait devant les articles demandés.
    if savoirs and DEMANDE_LA_LITTERATURE.search(normaliser(question)):
        savoirs = [f for f in savoirs if f.famille == 'litterature'] + [f for f in savoirs if f.famille != 'litterature']
    if savoirs:                                           # question de connaissance : les sources arrivent déjà classées
        phrases = []
        for f in savoirs[:maximum]:
            for morceau in re.split(r'(?<=[.!?])\s+(?=[A-ZÀ-Ü«])', f.texte):
                phrases.append(f"{morceau.rstrip('.')} [{f.id}].")
        return ' '.join(phrases)
    cles = racines(question)
    par_fait = [racines(f.texte) for f in faits]
    frequence = {}
    for termes in par_fait:
        for terme in termes:
            frequence[terme] = frequence.get(terme, 0) + 1
    notes = []
    for rang, (f, termes) in enumerate(zip(faits, par_fait)):
        communs = cles & termes
        note = sum(1.0 / frequence[c] for c in communs) / math.sqrt(max(len(termes), 1))
        notes.append((note, -rang, f))
    notes.sort(reverse=True)
    retenus = [f for note, _, f in notes[:maximum] if note > 0 and note >= 0.5 * notes[0][0]]
    if not retenus:
        return SILENCE
    phrases = []
    for f in retenus:                                   # un fait de plusieurs phrases : chaque phrase porte la citation
        for morceau in re.split(r'(?<=[.!?])\s+(?=[A-ZÀ-Ü«])', f.texte):
            phrases.append(f"{morceau.rstrip('.')} [{f.id}].")
    return ' '.join(phrases)


def repondre_serveur(question, faits, url, modele, cle=None, delai=None, consigne=None):
    """Moteur hôpital : serveur d'inférence à API « OpenAI-compatible » (vLLM, llama.cpp, Ollama, Scaleway).

    Délai par défaut 120 s, réglable par COPILOTE_DELAI : un modèle sur processeur seul peut dépasser deux minutes
    à la première question, avant que le serveur ait mis la fiche de faits en cache.
    """
    import requests
    delai = delai or float(os.environ.get('COPILOTE_DELAI', '120'))
    entetes = {'Content-Type': 'application/json'}
    if cle:
        entetes['Authorization'] = f'Bearer {cle}'
    corps = {'model': modele, 'messages': construire_messages(question, faits, consigne), 'temperature': 0,
             'max_tokens': 400}
    # Une API partagée demande parfois d'attendre (429) : on obéit, au plus cinq fois, en suivant son en-tête
    # Retry-After s'il existe. Un quota affiché à zéro (plan gratuit Mistral sur Medium, 10 octobre 2026) ne se
    # débloque pas en attendant : on abandonne tout de suite, l'appelant passe au mode suivant.
    for essai in range(6):
        reponse = requests.post(url.rstrip('/') + '/chat/completions', headers=entetes, json=corps, timeout=delai)
        if reponse.status_code != 429 or essai == 5 or reponse.headers.get('x-ratelimit-limit-req-minute') == '0':
            break
        time.sleep(min(60.0, float(reponse.headers.get('retry-after') or 2 ** essai)))
    reponse.raise_for_status()
    return reponse.json()['choices'][0]['message']['content'].strip()


def repondre_bedrock(question, faits, modele, region=None, consigne=None, delai=None):
    """Moteur cloud : Claude via Amazon Bedrock, servi depuis les régions européennes (profil d'inférence « eu. »).

    Réservé aux questions GÉNÉRALES (aucun fait d'analyse dans la fiche : voir service.py) : l'éditeur est
    américain et le service n'est pas certifié HDS. Identifiants AWS dans l'environnement (AWS_ACCESS_KEY_ID,
    AWS_SECRET_ACCESS_KEY) ; région par défaut AWS_REGION ou eu-central-1 (Francfort).
    """
    from anthropic import AnthropicBedrock
    region = region or os.environ.get('AWS_REGION', 'eu-central-1')
    client = AnthropicBedrock(aws_region=region, timeout=delai or float(os.environ.get('COPILOTE_DELAI', '120')))
    messages = construire_messages(question, faits, consigne)
    reponse = client.messages.create(model=modele, max_tokens=400, temperature=0, system=messages[0]['content'],
                                     messages=[{'role': 'user', 'content': messages[1]['content']}])
    return ''.join(bloc.text for bloc in reponse.content if getattr(bloc, 'type', '') == 'text').strip()


def interroger(question, lame=None, analyse_id=None, moteur='extractif', url=None, modele=None, cle=None,
               chemin_base=JOURNAL_LOGICIEL, journaliser=True, savoir='aucun'):
    faits, identifiant, trace = fiche_complete(question, lame, analyse_id, savoir, chemin_base)
    debut = time.perf_counter()
    erreur = None
    try:
        brut = repondre(question, faits, moteur, url, modele, cle)
    except Exception as exc:                      # serveur injoignable : on se tait, on ne devine pas
        brut, erreur = SILENCE, f"{type(exc).__name__}: {exc}"[:200]
    duree = time.perf_counter() - debut
    valide, motifs = valider(brut, faits)
    resultat = {'horodatage': time.strftime('%Y-%m-%dT%H:%M:%S'), 'question': question, 'lame': lame,
                'analyse_id': identifiant, 'moteur': moteur, 'modele': modele, 'reponse_brute': brut,
                'reponse': brut if valide else SILENCE, 'valide': valide, 'motifs': motifs, 'erreur': erreur,
                'secondes': round(duree, 3), 'faits_fournis': [f.id for f in faits], 'savoir': trace,
                'sources': {f.id: f.source for f in faits if f.source and f'[{f.id}]' in brut}}
    if journaliser:
        with open(JOURNAL_COPILOTE, 'a', encoding='utf-8') as flux:
            flux.write(json.dumps(resultat, ensure_ascii=False) + '\n')
    return resultat


if __name__ == '__main__':
    analyseur = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    analyseur.add_argument('question')
    analyseur.add_argument('--lame')
    analyseur.add_argument('--analyse', type=int)
    analyseur.add_argument('--moteur', choices=['extractif', 'serveur'], default='extractif')
    analyseur.add_argument('--url', default=os.environ.get('PATHOS_LLM_URL'))
    analyseur.add_argument('--modele', default=os.environ.get('PATHOS_LLM_MODELE', 'Qwen/Qwen2.5-7B-Instruct'))
    analyseur.add_argument('--cle', default=os.environ.get('PATHOS_LLM_CLE'))
    analyseur.add_argument('--savoir', choices=['aucun', 'local', 'ligne'], default='aucun',
                           help="aucun : journal seul ; local : référentiels de l'établissement ; ligne : plus la littérature")
    arguments = analyseur.parse_args()
    r = interroger(arguments.question, arguments.lame, arguments.analyse, arguments.moteur, arguments.url,
                   arguments.modele, arguments.cle, savoir=arguments.savoir)
    print(r['reponse'])
    if r['valide'] and r['sources']:
        print()
        print('Sources :')
        for identifiant, source in r['sources'].items():
            print(f'  [{identifiant}] {source}')
    if r['savoir'].get('requetes'):
        print()
        print("Sorti de l'établissement (termes du lexique uniquement) :")
        print('  ' + r['savoir']['requetes'][-1])
    if not r['valide']:
        print('\n[réponse du modèle rejetée par le validateur : ' + ' ; '.join(r['motifs']) + ']')
