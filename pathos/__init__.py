"""
Pathos Pro - noyau d'analyse de lames histologiques.

Outil de recherche et de second regard non contraignant. Hors circuit decisionnel.
Le pathologiste valide et signe.

Chaque module correspond a un engagement de la section 3.3.1 du memoire :

  lame.py         lecture des formats natifs de scanner          (engagement 1)
  coloration.py   normalisation de coloration avant extraction   (engagement 2)
  inference.py    adaptateur local ou distant                    (engagement 4)
  modele.py       ConvNeXt-Tiny + tete residuelle conserves      (engagement 5)
  journal.py      journalisation de chaque prediction, audit     (engagement 6)
"""

__version__ = '0.1.0'

# Destination d'usage, affichee dans l'interface et jointe a chaque export.
# Elle conditionne l'exemption de marquage CE (article 5.5 du reglement UE 2017/745).
DESTINATION_USAGE = (
    "Outil de recherche et de second regard non contraignant. "
    "N'intervient pas dans le circuit decisionnel. "
    "Ne constitue pas un dispositif medical certifie. "
    "Le pathologiste valide et signe."
)
