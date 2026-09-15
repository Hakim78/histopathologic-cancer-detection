"""
Profil de laboratoire : ce qui se calibre, et ce qui ne se touche pas.

Le probleme
-----------
Le meme logiciel installe dans deux laboratoires ne rencontre pas le meme tissu. La
coloration varie d'un automate a l'autre, le scanner impose sa resolution, et la
litterature mesure des ecarts d'AUC de 0,968 a 0,406 entre laboratoires sur cette
tache precise (Tellez et al., Medical Image Analysis 2019). Un outil qui ignore cette
variabilite rend des resultats dont personne ne connait le domaine de validite.

La ligne de partage
-------------------
CALIBRABLE : ce qui decrit le materiel du laboratoire. La reference de coloration, la
resolution du scanner, le seuil de nettete. Ajuster cela, c'est adapter l'instrument
au tissu qu'on lui presente. Le commentaire de `tuilage.VARIANCE_FLOU_MIN` le disait
deja : « il doit etre reetalonne par scanner avant tout usage reel ».

VERROUILLE : ce qui porte les performances publiees. Le seuil de decision de 0,50, le
seuil d'incertitude de 0,017 — 90e percentile mesure sur le test verrouille —, la bande
[0,05 ; 0,95], l'architecture. Sous le reglement IVDR, modifier un seuil de decision
est une modification du dispositif : les performances annoncees ne s'appliqueraient
plus, et plus personne ne saurait lesquelles s'appliquent.

Un logiciel qui laisse regler son seuil de decision dans un ecran de preferences
transforme chaque laboratoire en fabricant sans qu'il le sache.

Tracabilite
-----------
Le profil porte une empreinte, enregistree au journal a cote de celle du modele. Deux
comptes rendus produits sous des profils differents ne sont pas comparables, et cela
doit se lire, pas se deviner.
"""
import hashlib
import json
import os
from datetime import datetime, timezone

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHEMIN_DEFAUT = os.path.join(RACINE, 'journal', 'profil_laboratoire.json')

# Valeurs verrouillees. Elles ne sont pas exposees en ecriture : elles figurent ici
# pour etre AFFICHEES avec leur justification, afin que l'utilisateur sache ce qui
# n'est pas negociable et pourquoi.
VERROUILLE = {
    'seuil_decision': {
        'valeur': 0.50,
        'raison': ("Seuil auquel les performances publiées ont été mesurées : AUC "
                   "0,9979, sensibilité 97,94 %, spécificité 98,82 % sur 33 004 "
                   "patchs. Le modifier rendrait ces chiffres inapplicables."),
    },
    'seuil_incertitude': {
        'valeur': 0.017,
        'raison': ("90e percentile de l'écart-type mesure sur le test verrouillé. "
                   "Ce n'est pas un réglage : c'est une mesure."),
    },
    'bande_incertitude': {
        'valeur': [0.05, 0.95],
        'raison': ("Hors de cette bande, l'écart-type mesure ne porte aucune "
                   "information exploitable. Élargir la bande coûterait 30 passes "
                   "par tuile sans rien apprendre."),
    },
    'diametre_garanti_mm': {
        'valeur': 0.2,
        'raison': ("Seuil de la micrométastase, qui fixe le pas du balayage en deux "
                   "passes. L'augmenter ferait manquer des lésions que le système "
                   "s'engage a croiser."),
    },
}

# Valeurs calibrables, avec leurs bornes. Une borne n'est pas une precaution : hors
# de ces intervalles, le comportement mesure du systeme n'a jamais ete observe.
CALIBRABLE = {
    'part_tissu_min': {
        'defaut': 0.25, 'min': 0.05, 'max': 0.75,
        'libelle': "Proportion de tissu minimale par tuile",
        'aide': ("En dessous, la tuile est écartée avant inference. A baisser pour "
                 "un tissu très lache, a monter pour limiter le bord des coupes."),
    },
    'variance_flou_min': {
        'defaut': 100.0, 'min': 10.0, 'max': 500.0,
        'libelle': "Seuil de netteté (variance du laplacien)",
        'aide': ("A réétalonner PAR SCANNER. La littérature donne des taux de flou "
                 "de 0 à 30,1 % selon les appareils : un seuil hérite d'un autre "
                 "scanner signalé n'importe quoi."),
    },
    'couverture_lame_min': {
        'defaut': 0.02, 'min': 0.001, 'max': 0.20,
        'libelle': "Couverture tissulaire minimale d'une lame",
        'aide': "En dessous, la lame est signalée comme suspecte de mauvais cadrage.",
    },
    'seuil_reperage': {
        'defaut': 0.15, 'min': 0.05, 'max': 0.40,
        'libelle': "Seuil de la passe de repérage",
        'aide': ("Ce seuil n'est PAS un seuil de décision : il décide seulement ou "
                 "regarder de près. Un faux positif coûte une seconde passe locale, "
                 "un faux négatif coûte une lésion."),
    },
    'cote_tuile': {
        'defaut': 96, 'min': 96, 'max': 96,
        'libelle': "Côté de tuile (pixels)",
        'aide': ("Fixe par le modèle : il a été entraîné sur des patchs de 96 px. "
                 "Affiche pour information, non modifiable."),
    },
}


def _horodatage():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


class ProfilLaboratoire:
    """Identite, materiel et calibration d'un site. Un fichier par installation."""

    def __init__(self, chemin=None):
        self.chemin = chemin or CHEMIN_DEFAUT
        self.donnees = self._lire()

    def _defaut(self):
        return {
            'laboratoire': '',
            'site': '',
            'scanner': '',
            'coloration': 'H&E',
            # Dossier ou le scanner depose ses lames. Quand il est renseigne, il
            # remplace le dossier passe au lancement : la lame arrive du scanner,
            # pas de l'operateur.
            'dossier_surveille': '',
            'microns_par_pixel_defaut': None,
            'calibrable': {cle: spec['defaut'] for cle, spec in CALIBRABLE.items()},
            'reference_coloration': None,   # matrice etablie sur les lames du site
            # Branche lame entiere (UNI gele + ABMIL). Trois modes honnetes :
            # desactivee ; representations deposees a cote des lames ; serveur de
            # representations distant (declare, non cable dans cette version).
            'moteurs': {
                'mode_lame_entiere': 'desactivee',
                'licence_uni_acceptee': False,
                'serveur_representations': '',
            },
            'modifie_le': None,
            'modifie_par': None,
        }

    def _lire(self):
        if not os.path.exists(self.chemin):
            return self._defaut()
        with open(self.chemin, encoding='utf-8') as flux:
            donnees = json.load(flux)
        # Un profil ecrit par une version anterieure ne doit pas faire disparaitre
        # une cle : on complete plutot que de remplacer.
        base = self._defaut()
        base.update(donnees)
        base['calibrable'] = {**base['calibrable'], **(donnees.get('calibrable') or {})}
        base['moteurs'] = {**base['moteurs'], **(donnees.get('moteurs') or {})}
        return base

    def enregistrer(self, modifications, operateur=None):
        """Applique des modifications, en refusant tout ce qui est verrouille."""
        refuses = [cle for cle in modifications if cle in VERROUILLE]
        if refuses:
            raise ValueError(
                "Paramètres verrouillés, non modifiables : " + ', '.join(refuses)
                + ". Ils portent les performances publiees du modele.")

        calibrable = modifications.pop('calibrable', None) or {}
        for cle, valeur in calibrable.items():
            if cle not in CALIBRABLE:
                raise ValueError(f"Parametre inconnu : {cle}")
            spec = CALIBRABLE[cle]
            valeur = float(valeur)
            if not spec['min'] <= valeur <= spec['max']:
                raise ValueError(
                    f"{spec['libelle']} : {valeur} hors de l'intervalle mesure "
                    f"[{spec['min']} ; {spec['max']}].")
            self.donnees['calibrable'][cle] = valeur

        for cle in ('laboratoire', 'site', 'scanner', 'coloration',
                    'microns_par_pixel_defaut', 'reference_coloration'):
            if cle in modifications:
                self.donnees[cle] = modifications[cle]

        if 'dossier_surveille' in modifications:
            dossier = str(modifications['dossier_surveille'] or '').strip()
            # Un dossier absent ne doit pas etre enregistre en silence : le
            # laboratoire croirait ses lames surveillees alors que rien ne l'est.
            if dossier and not os.path.isdir(dossier):
                raise ValueError(f"Dossier surveillé introuvable sur ce poste : {dossier}")
            self.donnees['dossier_surveille'] = os.path.abspath(dossier) if dossier else ''

        moteurs = modifications.pop('moteurs', None)
        if moteurs:
            mode = moteurs.get('mode_lame_entiere', self.donnees['moteurs']['mode_lame_entiere'])
            if mode not in ('desactivee', 'representations', 'distant'):
                raise ValueError(f"Mode de branche lame entière inconnu : {mode}")
            licence = bool(moteurs.get('licence_uni_acceptee',
                                       self.donnees['moteurs']['licence_uni_acceptee']))
            # Les representations UNI sont des derives d'un modele sous licence non
            # commerciale : aucun mode qui les consomme sans acceptation explicite.
            if mode != 'desactivee' and not licence:
                raise ValueError("La licence UNI (CC-BY-NC-SA 4.0) doit être acceptée "
                                 "avant d'activer la branche lame entière.")
            self.donnees['moteurs'] = {
                'mode_lame_entiere': mode,
                'licence_uni_acceptee': licence,
                'serveur_representations': str(moteurs.get(
                    'serveur_representations',
                    self.donnees['moteurs']['serveur_representations']) or ''),
            }

        self.donnees['modifie_le'] = _horodatage()
        self.donnees['modifie_par'] = operateur
        os.makedirs(os.path.dirname(self.chemin), exist_ok=True)
        # Ecriture atomique : un arret pendant l'ecriture ne doit pas laisser un
        # profil a moitie ecrit, donc un laboratoire sans calibration au redemarrage.
        temporaire = f"{self.chemin}.{os.getpid()}.tmp"
        with open(temporaire, 'w', encoding='utf-8') as flux:
            json.dump(self.donnees, flux, ensure_ascii=False, indent=2)
            flux.flush()
            os.fsync(flux.fileno())
        os.replace(temporaire, self.chemin)
        return self.donnees

    @property
    def empreinte(self):
        """Empreinte du profil, a journaliser a cote de celle du modele.

        Elle ne porte QUE ce qui influence un resultat. L'identite du laboratoire
        n'en fait pas partie : renommer un site ne change aucune prediction, et
        deux resultats identiques doivent porter la meme empreinte.
        """
        influent = {
            'calibrable': self.donnees['calibrable'],
            'reference_coloration': self.donnees.get('reference_coloration'),
            'verrouille': {cle: spec['valeur'] for cle, spec in VERROUILLE.items()},
        }
        brut = json.dumps(influent, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(brut.encode('utf-8')).hexdigest()[:16]

    def resume(self):
        return {
            **self.donnees,
            'empreinte': self.empreinte,
            'calibrable_specifications': CALIBRABLE,
            'verrouille': VERROUILLE,
            'chemin': self.chemin,
            'calibre': bool(self.donnees.get('reference_coloration')),
        }

    def valeur(self, cle):
        return self.donnees['calibrable'].get(cle, CALIBRABLE[cle]['defaut'])
