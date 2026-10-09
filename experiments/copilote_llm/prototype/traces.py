"""Traces du copilote : une trace par question, lisible dans Langfuse, question par question et dans le temps.

MLflow mesure des LOTS (une évaluation = un run). Langfuse suit chaque question réelle : la fiche construite,
la compétence appliquée, chaque tentative de moteur avec sa réponse brute, le verdict du validateur, le temps
de chaque étape ; on y trie, filtre, note et commente les réponses au fil des jours.

Deux garde-fous, parce que les traces quittent la machine :
  - rien ne part sans COPILOTE_TRACES=langfuse ET les clés LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY ;
  - réservé aux données de DÉMONSTRATION. Dans la pile de l'hôpital, ces variables n'existent pas : le journal
    local (journal_copilote.jsonl) reste la seule trace, et contient déjà les mêmes champs.
Hôte : LANGFUSE_HOST (défaut : https://cloud.langfuse.com, région Europe, Irlande). Une instance auto-hébergée
(code MIT) prend la même adresse.

Une trace = une observation racine « question » (chain), avec pour enfants :
  fiche        (retriever)   faits de la fiche, mode de savoir, compétences, consigne ajoutée
  <mode>       (generation)  chaque tentative : modèle, réponse brute, secondes, ou erreur
  validateur   (guardrail)   verdict et motifs de la tentative
Scores de la trace : valide (booléen), silence (booléen), moteur (catégorie), secondes (numérique).
Session = la lame (ou l'identifiant d'analyse) : toutes les questions posées sur une lame se lisent ensemble.
"""
import contextlib
import os
import sys

ACTIF = os.environ.get('COPILOTE_TRACES') == 'langfuse'
HOTE = os.environ.get('LANGFUSE_HOST') or os.environ.get('LANGFUSE_BASE_URL') or 'https://cloud.langfuse.com'
_CLIENT = None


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
        _CLIENT = Langfuse(base_url=HOTE, environment=os.environ.get('COPILOTE_ENVIRONNEMENT', 'demonstration'),
                           release=os.environ.get('COPILOTE_VERSION'))
        print(f"traces : envoyées à {HOTE} (données de démonstration seulement)", file=sys.stderr)
    return _CLIENT


class Trace:
    """Ce que le service appelle au fil d'une question. Chaque méthode ne fait rien si les traces sont coupées."""

    def __init__(self, racine, lf):
        self.racine, self.lf = racine, lf

    def fiche(self, faits, trace_savoir, competences, consigne, faits_envoyes):
        if not self.lf:
            return
        obs = self.lf.start_observation(name='fiche', as_type='retriever',
                                        input={'savoir': trace_savoir, 'competences': competences, 'consigne': consigne},
                                        output=[{'id': f.id, 'famille': f.famille, 'texte': f.texte} for f in faits],
                                        metadata={'faits_envoyes': faits_envoyes})
        obs.end()

    def tentative(self, essai):
        if not self.lf:
            return
        nom = essai['mode']
        if essai.get('erreur'):
            obs = self.lf.start_observation(name=nom, as_type='generation', model=essai.get('modele'), level='ERROR',
                                            status_message=essai['erreur'], metadata={'secondes': essai.get('secondes')})
            obs.end()
            return
        obs = self.lf.start_observation(name=nom, as_type='generation' if nom != 'extractif' else 'tool',
                                        model=essai.get('modele'), output=essai.get('reponse_brute'),
                                        metadata={'secondes': essai.get('secondes')})
        obs.end()
        garde = self.lf.start_observation(name='validateur', as_type='guardrail', input=essai.get('reponse_brute'),
                                          output={'valide': essai.get('valide'), 'motifs': essai.get('motifs')},
                                          level='DEFAULT' if essai.get('valide') else 'WARNING')
        garde.end()

    def fin(self, resultat):
        if not self.lf:
            return
        self.racine.update(output={'reponse': resultat['reponse'], 'moteur': resultat['moteur'],
                                   'faits_cites': [f['id'] for f in resultat['faits_cites']]})
        self.lf.score_current_trace(name='valide', value=resultat['moteur'] != 'silence', data_type='BOOLEAN')
        self.lf.score_current_trace(name='silence', value=bool(resultat.get('silence')), data_type='BOOLEAN')
        self.lf.score_current_trace(name='moteur', value=resultat['moteur'], data_type='CATEGORICAL')
        self.lf.score_current_trace(name='secondes', value=float(resultat['secondes']), data_type='NUMERIC')


@contextlib.contextmanager
def question(texte, lame=None, analyse_id=None):
    """Ouvre la trace d'une question. Sans Langfuse, rend un objet inerte : le service ne change pas de code."""
    lf = client()
    if lf is None:
        yield Trace(None, None)
        return
    from langfuse import propagate_attributes
    session = lame or (f'analyse-{analyse_id}' if analyse_id else None)
    # La session (la lame) et la version se posent AVANT d'ouvrir la trace : elles se propagent à tous ses enfants.
    with propagate_attributes(session_id=session, version=os.environ.get('COPILOTE_VERSION'), tags=['copilote']):
        with lf.start_as_current_observation(name='question', as_type='chain',
                                             input={'question': texte, 'lame': lame, 'analyse_id': analyse_id}) as racine:
            yield Trace(racine, lf)
    lf.flush()
