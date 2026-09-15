# -*- coding: utf-8 -*-
"""Bascule de Pathos Pro vers le theme A : produit clair, couleurs du deck.

Trois etages :
  1. les jetons de :root passent au clair ;
  2. chaque litteral pense pour le sombre recoit son equivalent clair ;
  3. une couche de composants modernes est ajoutee en fin de feuille : selects a
     chevron, segmented control, cartes, barres de defilement, et le chrome pose
     SUR l'image qui, lui, reste sombre pour tenir sur le tissu.
"""
import io

p = 'pathos/web/style.css'
s = io.open(p, encoding='utf-8').read()

# ---------- 1. jetons ----------
jetons = [
    ('--fond: #14171d;', '--fond: #F2F2F2;'),
    ('--fond-panneau: #1b1f27;', '--fond-panneau: #FFFFFF;'),
    ('--fond-bloc: #222731;', '--fond-bloc: #F7F6FA;'),
    ('--fond-creux: #171a21;', '--fond-creux: #EFEDF4;'),
    ('--bordure: #2e3540;', '--bordure: #E2DFEA;'),
    ('--bordure-douce: #262c35;', '--bordure-douce: #EAE7F1;'),
    ('--texte: #eceef1;', '--texte: #121417;'),
    ('--texte-second: #949cab;', '--texte-second: #6B6676;'),
    ('--texte-tertiaire: #838c9b;', '--texte-tertiaire: #77747F;\n  --texte-faible: #77747F;'),
    ('--selection: rgb(0, 153, 255);', '--selection: #5B3FB8;'),
    ('--alerte: #d99a1e;', '--alerte: #B9720F;'),
    ('--rayon: 6px;', '--rayon: 10px;'),
    ('--rayon-interne: 4px;', '--rayon-interne: 8px;'),
]
for a, b in jetons:
    assert a in s, a
    s = s.replace(a, b)

# ---------- 2. litteraux ----------
import re
# voiles blancs -> voiles sombres, meme opacite (les zones sur image sont
# redeclarees a l'etage 3)
s = re.sub(r'rgba\(255, 255, 255, (\.\d+)\)', r'rgba(18, 20, 23, \1)', s)

litteraux = [
    ('#0f1116', '#DFDDE7'),            # fond de la zone image
    ('#0c0e12', '#E8E6F0'),            # accueil et fonds d'images
    ('#232a35', '#F1EFF7'),            # survols de navigation
    ('#2a313c', '#F3F1F8'),            # survol liste
    ('#2b3542', '#EDE8F8'),            # element actif de liste
    ('#212832', '#F3F1F8'),            # survols regions et similaires
    ('#2e3540', '#EAE7F1'),            # kbd, disabled, provenance
    ('#3a424f', '#D8D4E2'),            # bordure kbd
    ('#74c98e', '#2E7D4F'), ('#6cbf8a', '#2E7D4F'),
    ('#e88f8f', '#B3403A'), ('#ef8f8f', '#B3403A'), ('#e06c6c', '#B3403A'),
    ('#ff9a9a', '#C0392B'),
    ('#e0a020', '#A8690D'), ('#e5b556', '#A8690D'),
    ('#f0c674', '#9A6208'), ('#d9b06a', '#8A6A2F'),
    ('rgba(224, 160, 32, .16)', 'rgba(185, 114, 15, .13)'),
    ('rgba(240, 198, 116, .12)', 'rgba(185, 114, 15, .12)'),
    ('rgba(108, 191, 138, .16)', 'rgba(46, 125, 79, .13)'),
    ('rgba(79, 195, 247, .1)', 'rgba(91, 63, 184, .10)'),
    ('rgba(79, 195, 247, .16)', 'rgba(91, 63, 184, .12)'),
    ('rgba(79, 195, 247, .45)', 'rgba(91, 63, 184, .45)'),
    ('rgba(79, 195, 247, .5)', 'rgba(91, 63, 184, .5)'),
    ('rgba(0, 153, 255, .28)', '#5B3FB8'),
    ('#a8d8ff', '#FFFFFF'),
    ('#04223a', '#FFFFFF'),            # texte des boutons primaires
    ('#08131c', '#FFFFFF'),            # texte des outils actifs
    ('rgba(0, 0, 0, .66)', 'rgba(18, 20, 23, .40)'),
    ('0 18px 48px rgba(0, 0, 0, .55)', '0 18px 48px rgba(31, 24, 66, .18)'),
    ('0 4px 16px rgba(0, 0, 0, .3)', '0 4px 16px rgba(31, 24, 66, .16)'),
    ('0 2px 12px rgba(0, 0, 0, .45)', '0 2px 12px rgba(31, 24, 66, .22)'),
    ('0 6px 26px rgba(0, 0, 0, .65)', '0 6px 26px rgba(31, 24, 66, .22)'),
    ('var(--fond-bloc, #161a21)', '#FFFFFF'),
]
for a, b in litteraux:
    s = s.replace(a, b)

# ---------- 3. couche de composants ----------
s += '''

/* ===================== Theme A : produit clair, 31 aout 2026 =====================
   Direction choisie sur maquettes : fond #F2F2F2, panneaux blancs, violet #5B3FB8
   reserve aux actions et a la selection. Reference de niveau de composant : les
   visionneuses produit actuelles. Le chrome pose SUR l'image reste sombre : il doit
   tenir sur du tissu clair. */

/* Cartes : blanches, bord discret, ombre douce. */
.bloc {
  background: #FFFFFF;
  border: 1px solid #ECE9F2;
  box-shadow: 0 1px 2px rgba(18, 20, 23, .04);
}
#colonne-gauche, #colonne-droite { background: #FAFAFC; }
.accueil-carte { box-shadow: 0 16px 48px rgba(31, 24, 66, .14); border-color: #ECE9F2; }

/* Selects modernes : fleche dessinee, blanc, arrondi, etats francs. */
select {
  appearance: none; -webkit-appearance: none;
  background-color: #FFFFFF;
  background-image: url("data:image/svg+xml;charset=utf-8,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='8'%3E%3Cpath d='M1 1.5l5 5 5-5' fill='none' stroke='%236B6676' stroke-width='1.8' stroke-linecap='round'/%3E%3C/svg%3E");
  background-repeat: no-repeat;
  background-position: right 12px center;
  border: 1px solid var(--bordure);
  border-radius: 10px;
  padding: 9px 34px 9px 12px;
  font: inherit; font-size: 12.5px; color: var(--texte);
  cursor: pointer;
  transition: border-color .12s, box-shadow .12s;
}
select:hover { border-color: #C9C2DC; }
.choix-prealable select { background-color: #FFFFFF; }

/* Champs de saisie au meme registre. */
#commentaire, #accueil-session input, #form-profil input, #recherche-cas {
  background: #FFFFFF; border: 1px solid var(--bordure); border-radius: 10px;
  transition: border-color .12s;
}
#commentaire:hover, #accueil-session input:hover,
#form-profil input:hover, #recherche-cas:hover { border-color: #C9C2DC; }

/* Bouton primaire : violet du deck, blanc, releve au survol. */
button.primaire, dialog button {
  background: var(--selection); color: #FFFFFF; border-radius: 10px;
  box-shadow: 0 1px 2px rgba(31, 24, 66, .18);
}
button.primaire:hover:not(:disabled), dialog button:hover { filter: none; background: #4F35A5; }
button.primaire:disabled { background: #E5E2EE; color: var(--texte-tertiaire); box-shadow: none; }

/* Onglets du panneau droit : segmented control. */
#onglets {
  background: #F1EFF6; border-radius: 10px; padding: 3px; gap: 3px;
}
#onglets button {
  border-radius: 8px; border-bottom: none; background: transparent;
  color: var(--texte-second); font-weight: 600;
}
#onglets button.actif {
  background: #FFFFFF; color: var(--texte);
  border-bottom: none; box-shadow: 0 1px 2px rgba(18, 20, 23, .10);
}

/* Vues du bandeau : pastilles, l'active en lavis violet. */
#vues button { border-radius: 999px; padding: 5px 14px; }
#vues button.actif {
  background: #EDE8F8; color: #5B3FB8; border-color: transparent; font-weight: 600;
}

/* Pastille du modele : puce blanche cerclee, comme une etiquette de version. */
.pastille { background: #FFFFFF; border: 1px solid var(--bordure); }

/* Barres de defilement discretes du theme clair. */
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: #D6D2E0; border-radius: 8px; border: 2px solid #FAFAFC; }
::-webkit-scrollbar-thumb:hover { background: #C4BFD3; }
::-webkit-scrollbar-track { background: transparent; }

/* ---- Chrome pose sur l'image : il reste sombre, quel que soit le theme. ---- */
#paliers-zoom button { background: rgba(15, 17, 22, .58); color: #E8EAF0; }
#paliers-zoom button:hover { background: rgba(15, 17, 22, .78); color: #FFFFFF; }
#paliers-zoom button.actif { background: var(--selection); color: #FFFFFF; }
#outil-mesure, #outils-vue button[data-outil] {
  background: rgba(15, 17, 22, .72); border: 1px solid rgba(255, 255, 255, .18);
  color: #E8EAF0;
}
#outil-mesure:hover, #outils-vue button[data-outil]:hover { border-color: #B7A6F5; }
#mesure-valeur {
  background: rgba(15, 17, 22, .84); border-color: rgba(183, 166, 245, .6);
  color: #CDBEFF;
}
#grille-couverture { background: rgba(15, 17, 22, .84); }
.cadran-fond { fill: rgba(15, 17, 22, .62); }
.cadran-piste { stroke: rgba(255, 255, 255, .22); }
.cadran-graduation { stroke: rgba(255, 255, 255, .4); }
#cadran-valeur { color: #F2F2F5; }
#minimap { background: rgba(15, 17, 22, .45); box-shadow: 0 2px 12px rgba(31, 24, 66, .25), 0 0 0 1px rgba(255, 255, 255, .35); }
'''

io.open(p, 'w', encoding='utf-8').write(s)
print('theme clair applique,', len(s.splitlines()), 'lignes')
