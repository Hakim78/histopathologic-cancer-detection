"""Traces du copilote : une trace par question, lisible dans Langfuse, question par question et dans le temps.

MLflow mesure des LOTS (une évaluation = un run). Langfuse suit chaque question réelle : la fiche construite,
la compétence appliquée, chaque tentative de moteur avec sa réponse brute, le verdict du validateur, le temps
de chaque étape, et le retour du pathologiste ; on y trie, filtre, note et commente les réponses au fil des jours.

Deux garde-fous, parce que les traces quittent la machine :
  - rien ne part sans COPILOTE_TRACES=langfuse ET les clés LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY ;
  - réservé aux données de DÉMONSTRATION. Dans la pile de l'hôpital, ces variables n'existent pas : le journal
    local (journal_copilote.jsonl) reste la seule trace, et contient déjà les mêmes champs.
Et un masque, appliqué dans l'application avant tout envoi (jamais côté serveur) : adresses électroniques,
numéros de téléphone, dates de naissance et noms précédés d'une civilité sont remplacés par « [masqué] ».

Hôte : LANGFUSE_BASE_URL (défaut : https://cloud.langfuse.com, région Europe, Irlande). Une instance
auto-hébergée (code MIT) prend la même adresse.

Une trace = une observation racine « copilote-question » (chain), avec pour enfants :
  fiche        (retriever)   faits de la fiche, mode de savoir, compétences, consigne ajoutée
  <mode>       (generation)  chaque tentative : modèle, réponse brute, secondes ; (tool) pour le moteur sans modèle
  validateur   (guardrail)   verdict et motifs de la tentative
Scores posés par le service : valide, silence (booléens), moteur (catégorie), secondes (numérique).
Score posé par le pathologiste depuis l'interface (POST /retour) : reponse_utile (booléen) avec son commentaire.
Session = la lame (ou l'identifiant d'analyse) : toutes les questions posées sur une lame se lisent ensemble.

Pratiques suivies (documentation Langfuse, 10 octobre 2026) : attributs propagés avant l'ouverture de la trace,
entrée et sortie posées explicitement sur la racine, observations manuelles toujours terminées, masque dans
l'application, flush après chaque question et shutdown à l'arrêt du service.
"""
import contextlib
import os
import re
import sys

ACTIF = os.environ.get('COPILOTE_TRACES') == 'langfuse'
HOTE = os.environ.get('LANGFUSE_BASE_URL') or os.environ.get('LANGFUSE_HOST') or 'https://cloud.langfuse.com'
_CLIENT = None
MASQUE = '[masqué]'
SENSIBLE = [re.compile(m, re.I) for m in (
    r"[\w.+-]+@[\w-]+\.[\w.-]+",                                          # adresse électronique
    r"(?<!\d)(?:\+33|0)\s?[1-9](?:[\s.-]?\d{2}){4}(?!\d)",               # téléphone français
    r"\b(?:ne|nee|né|née)\s+le\s+\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}",        # date de naissance
    r"\b(?:mme|mlle|madame|monsieur|m\.|mr|dr|docteur|pr)\s+[A-ZÀ-Ý][\w'-]+(?:\s+[A-ZÀ-Ý][\w'-]+)?",   # civilité + nom
)]


def masquer(*, data, **_):
    """Masque appliqué par le SDK à toute donnée posée sur une observation, avant l'envoi."""
    if isinstance(data, str):
        for motif in SENSIBLE:
            data = motif.sub(MASQUE, data)
        return data
    if isinstance(data, dict):
        return {k: masquer(data=v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [masquer(data=v) for v in data]
    return data


def client():
    """Le client Langfuse, créé une fois ; None si les traces sont coupées ou les clés absentes."""
    global _CLIENT
    if not ACTIF:
        return None
    if _CLIENT is None:
        if not (os.environ.get('LANGFUSE_PUBLIC_KEY') and os.environ.get('LANGFUSE_SECRET_KEY')):
            print("traces : COPILOTE_TRACES=langfuse mais clés LANGFUSE_* absentes, traces coupées", file=sys.stderr)
            return None
        from langfuse import Langfuse
        _CLIENT = Langfuse(base_url=HOTE, mask=masquer, release=os.environ.get('COPILOTE_VERSION'))
        print(f"traces : envoyées à {HOTE} (données de démonstration seulement, masque actif)", file=sys.stderr)
    return _CLIENT


def arreter():
    """À l'arrêt du service : vide la file et ferme les fils d'envoi (recommandé pour un service qui tourne longtemps)."""
    if _CLIENT is not None:
        _CLIENT.shutdown()


class Trace:
    """Ce que le service appelle au fil d'une question. Chaque méthode ne fait rien si les traces sont coupées."""

    def __init__(self, racine, lf):
        self.racine, self.lf = racine, lf
        self.identifiant = lf.get_current_trace_id() if lf else None

    def fiche(self, faits, trace_savoir, competences, consigne, faits_envoyes):
        if not self.lf:
            return
        obs = self.racine.start_observation(name='fiche', as_type='retriever',
                                            input={'savoir': trace_savoir, 'competences': competences, 'consigne': consigne},
                                            output=[{'id': f.id, 'famille': f.famille, 'texte': f.texte} for f in faits],
                                            metadata={'faits_envoyes': faits_envoyes})
        obs.end()

    def tentative(self, essai):
        if not self.lf:
            return
        nom, modele = essai['mode'], essai.get('modele')
        if essai.get('erreur'):
            obs = self.racine.start_observation(name=nom, as_type='generation', model=modele, level='ERROR',
                                                status_message=essai['erreur'], metadata={'secondes': essai.get('secondes')})
            obs.end()
            return
        obs = self.racine.start_observation(name=nom, as_type='generation' if nom != 'extractif' else 'tool', model=modele,
                                            output=essai.get('reponse_brute'), metadata={'secondes': essai.get('secondes')})
        obs.end()
        garde = self.racine.start_observation(name='validateur', as_type='guardrail', input=essai.get('reponse_brute'),
                                              output={'valide': essai.get('valide'), 'motifs': essai.get('motifs')},
                                              level='DEFAULT' if essai.get('valide') else 'WARNING')
        garde.end()

    def fin(self, resultat):
        if not self.lf:
            return
        self.racine.update(output={'reponse': resultat['reponse'], 'moteur': resultat['moteur'],
                                   'faits_cites': [f['id'] for f in resultat['faits_cites']]},
                           metadata={'competences': resultat.get('competences'), 'faits_envoyes': resultat.get('faits_envoyes')})
        self.lf.score_current_trace(name='valide', value=resultat['moteur'] != 'silence', data_type='BOOLEAN')
        self.lf.score_current_trace(name='silence', value=bool(resultat.get('silence')), data_type='BOOLEAN')
        self.lf.score_current_trace(name='moteur', value=resultat['moteur'], data_type='CATEGORICAL')
        self.lf.score_current_trace(name='secondes', value=float(resultat['secondes']), data_type='NUMERIC')


@contextlib.contextmanager
def question(texte, lame=None, analyse_id=None, utilisateur=None, origine=None):
    """Ouvre la trace d'une question. Sans Langfuse, rend un objet inerte : le service ne change pas de code.

    utilisateur : pseudonyme stable du praticien (empreinte, jamais son nom), pour suivre un utilisateur dans le temps ;
    origine : d'où vient la question (visionneuse, page, api), posée en étiquette.
    """
    lf = client()
    if lf is None:
        yield Trace(None, None)
        return
    from langfuse import propagate_attributes
    session = lame or (f'analyse-{analyse_id}' if analyse_id else None)
    # La session (la lame), l'environnement et la version se posent AVANT d'ouvrir la trace : ils se propagent à
    # toutes ses observations.
    with propagate_attributes(session_id=session, user_id=utilisateur, trace_name='copilote-question',
                              tags=['copilote'] + ([origine] if origine else []),
                              environment=os.environ.get('COPILOTE_ENVIRONNEMENT', 'demonstration'),
                              version=os.environ.get('COPILOTE_VERSION')):
        with lf.start_as_current_observation(name='copilote-question', as_type='chain',
                                             input={'question': texte, 'lame': lame, 'analyse_id': analyse_id}) as racine:
            yield Trace(racine, lf)
    lf.flush()


def retour(identifiant, utile, commentaire=None):
    """Retour du pathologiste sur une réponse, posé comme score sur sa trace. Vrai si envoyé."""
    lf = client()
    if lf is None or not identifiant:
        return False
    lf.create_score(trace_id=identifiant, name='reponse_utile', value=bool(utile), data_type='BOOLEAN',
                    comment=masquer(data=commentaire) if commentaire else None)
    lf.flush()
    return True
