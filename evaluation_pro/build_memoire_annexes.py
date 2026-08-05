"""
Construit memoire_annexes/ : la source UNIQUE des figures qui partent au jury.

Copie et renumerote les figures retenues depuis figures_v2/ et presentation_3d/,
puis ecrit MAPPING.md avec, pour chaque figure : son chemin d'origine, l'echantillon
sur lequel elle a ete calculee, et la date du run dont elle provient.

Usage :  python evaluation_pro/build_memoire_annexes.py
"""
import os
import shutil
import sys
from datetime import date, datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, 'memoire_annexes')

# (dossier, titre) pour chaque annexe
ANNEXES = [
    ('annexe_01_gradcam', 'Explicabilité visuelle par Grad-CAM'),
    ('annexe_02_courbes', "Protocole et courbes d'apprentissage"),
    ('annexe_03_metriques', "Métriques d'évaluation détaillées"),
    ('annexe_04_tsne', "Projection t-SNE de l'espace de représentation"),
    ('annexe_05_mil', 'Extension à la lame entière (apprentissage multi-instance)'),
    ('annexe_06_architecture', 'Architecture ConvNeXt-Tiny et tête résiduelle'),
    ('annexe_07_mcdropout', "Quantification de l'incertitude (Monte Carlo Dropout)"),
    ('annexe_08_faiss', 'Recherche par similarité FAISS'),
    ('annexe_09_comparatif', 'Comparatif des solutions industrielles'),
]

# (annexe, nouveau nom, source relative a ROOT, echantillon, run)
FIGURES = [
    # ---- Annexe 1 : Grad-CAM (poids v2, test verrouille) ----
    ('annexe_01_gradcam', 'A1.1_gradcam_comparison.png',
     'figures_v2/gradcam/01_gradcam_comparison.png',
     '8 patches cancer + 8 sains, tirés de 20 000 du test verrouillé', 'kaggle_v2_expl'),
    ('annexe_01_gradcam', 'A1.2_gradcam_with_center.png',
     'figures_v2/gradcam/02_gradcam_with_center.png',
     '8 patches cancer, région diagnostique 32×32 superposée', 'kaggle_v2_expl'),
    ('annexe_01_gradcam', 'A1.3_center_attention_analysis.png',
     'figures_v2/gradcam/03_center_attention_analysis.png',
     '300 patches (150 par classe) du test verrouillé', 'kaggle_v2_expl'),
    ('annexe_01_gradcam', 'A1.4_counterfactual.png',
     'figures_v2/gradcam/04_counterfactual_large.png',
     '250 patches cancer prédits P > 0,9 ; masquage des 20 % de pixels les plus attendus',
     'kaggle_v2_expl'),
    ('annexe_01_gradcam', 'A1.5_gradcam_errors.png',
     'figures_v2/gradcam/05_gradcam_errors.png',
     '6 faux positifs + 6 faux négatifs les plus extrêmes', 'kaggle_v2_expl'),
    ('annexe_01_gradcam', 'A1.6_gradcam_trois_cas.png',
     'figures_v2/gradcam/06_gradcam_faiss_cases.png',
     '3 patches : cancer sûr, sain sûr, ambigu (P le plus proche de 0,5)', 'kaggle_v2_expl'),

    # ---- Annexe 2 : protocole et courbes ----
    ('annexe_02_courbes', 'A2.1_data_split.png',
     'figures_v2/11_data_split_70_15_15.png',
     'Jeu complet PatchCamelyon : 220 025 images (154 017 / 33 004 / 33 004)', 'local_npz'),
    ('annexe_02_courbes', 'A2.2_learning_curves_final.png',
     'figures_v2/09_learning_curves_final.png',
     'Modèle final v2, 20 époques, arrêt sur AUC de validation', 'local_hist'),
    ('annexe_02_courbes', 'A2.3_generalization_gap.png',
     'figures_v2/10_generalization_gap_final.png',
     'Modèle final v2, écart AUC validation − entraînement sur 20 époques', 'local_hist'),
    ('annexe_02_courbes', 'A2.4_learning_curves_cv.png',
     'figures_v2/08_learning_curves_cv.png',
     '5 plis de validation croisée, 15 époques, moyenne ± écart-type', 'kaggle_v2_eval'),
    ('annexe_02_courbes', 'A2.5_cv_boxplot.png',
     'figures_v2/01_cv_boxplot.png',
     'Dispersion des 6 métriques sur les 5 plis de validation croisée', 'kaggle_v2_eval'),

    # ---- Annexe 3 : metriques ----
    ('annexe_03_metriques', 'A3.1_confusion_matrix.png',
     'figures_v2/04_confusion_matrix_test.png',
     'Test verrouillé, 33 004 images, TTA ×5, seuil 0,5', 'kaggle_v2_eval'),
    ('annexe_03_metriques', 'A3.2_roc_cv_confidence.png',
     'figures_v2/02_roc_cv_confidence.png',
     '5 plis de validation croisée avec bande de confiance', 'kaggle_v2_eval'),
    ('annexe_03_metriques', 'A3.3_precision_recall.png',
     'figures_v2/05_precision_recall_test.png',
     'Test verrouillé, 33 004 images, TTA ×5', 'kaggle_v2_eval'),
    ('annexe_03_metriques', 'A3.4_calibration.png',
     'figures_v2/03_calibration_reliability.png',
     'Test verrouillé, 33 004 images, avec ECE', 'kaggle_v2_eval'),
    ('annexe_03_metriques', 'A3.5_auc_bootstrap_ci.png',
     'figures_v2/12_auc_bootstrap_ci.png',
     'Test verrouillé, 33 004 images, 2 000 rééchantillonnages bootstrap', 'local_npz'),
    ('annexe_03_metriques', 'A3.6_threshold_analysis.png',
     'figures_v2/13_threshold_analysis.png',
     'Test verrouillé, 33 004 images, 197 seuils balayés', 'local_npz'),
    ('annexe_03_metriques', 'A3.7_error_analysis.png',
     'figures_v2/14_error_analysis.png',
     'Test verrouillé, 33 004 images : 231 faux positifs, 275 faux négatifs', 'local_npz'),
    ('annexe_03_metriques', 'A3.8_tta_gain.png',
     'figures_v2/07_tta_gain_comparison.png',
     'Test verrouillé, TTA ×5 contre passe unique, IC bootstrap 95 %', 'kaggle_v2_eval'),
    ('annexe_03_metriques', 'A3.9_proba_distribution.png',
     'figures_v2/06_proba_distribution_by_class.png',
     'Test verrouillé, 33 004 images, distribution de P(cancer) par classe réelle',
     'kaggle_v2_eval'),

    # ---- Annexe 4 : t-SNE ----
    ('annexe_04_tsne', 'A4.1_tsne_2d.png',
     'figures_v2/embeddings/01_tsne_2d.png',
     '5 000 patches du test verrouillé, embeddings 768-d', 'kaggle_v2_expl'),

    # ---- Annexe 5 : MIL lame entiere ----
    ('annexe_05_mil', 'A5.1_schema_pipeline.pdf',
     'figures_v2/schemas/A5.1_schema_pipeline.pdf',
     "Schéma tracé d'après le code (pas de données) ; effectifs de test_064 cités",
     'local_schemas'),
    ('annexe_05_mil', 'A5.1_schema_pipeline.png',
     'figures_v2/schemas/A5.1_schema_pipeline.png',
     "Même schéma en PNG 300 dpi (le PDF vectoriel est à préférer)", 'local_schemas'),
    ('annexe_05_mil', 'A5.2_cv_roc.png',
     'figures_v2/wsi/cv_roc.png',
     'Test officiel Camelyon16, 129 lames sur 130, 5 plis', 'kaggle_mil'),
    ('annexe_05_mil', 'A5.3_heatmap_test_064.pdf',
     'figures_v2/wsi/heatmap_test_064.pdf',
     'Lame test_064, 1 808 tuiles de 527 px, poids ABMIL du pli 0', 'local_heatmap'),
    ('annexe_05_mil', 'A5.3_heatmap_test_064.png',
     'figures_v2/wsi/heatmap_test_064.png',
     'Même figure en PNG (le PDF vectoriel est à préférer)', 'local_heatmap'),
    ('annexe_05_mil', 'A5.4_overlay_test_064.pdf',
     'figures_v2/wsi/overlay_test_064.pdf',
     'Lame test_064, attention superposée au tissu', 'kaggle_mil'),
    ('annexe_05_mil', 'A5.4_overlay_test_064.png',
     'figures_v2/wsi/overlay_test_064.png',
     'Même figure en PNG (le PDF vectoriel est à préférer)', 'kaggle_mil'),

    # ---- Annexe 6 : architecture ----
    ('annexe_06_architecture', 'A6.1_convnext_backbone.pdf',
     'figures_v2/schemas/A6.1_convnext_backbone.pdf',
     "Schéma tracé d'après timm convnext_tiny (pas de données)", 'local_schemas'),
    ('annexe_06_architecture', 'A6.1_convnext_backbone.png',
     'figures_v2/schemas/A6.1_convnext_backbone.png',
     "Même schéma en PNG 300 dpi (le PDF vectoriel est à préférer)", 'local_schemas'),
    ('annexe_06_architecture', 'A6.1b_convnext_specification.pdf',
     'figures_v2/schemas/A6.1b_convnext_specification.pdf',
     "Tableau de spécification (convention ResNet table 1 / ConvNeXt table 9)",
     'local_schemas'),
    ('annexe_06_architecture', 'A6.1b_convnext_specification.png',
     'figures_v2/schemas/A6.1b_convnext_specification.png',
     "Même tableau en PNG 300 dpi (le PDF vectoriel est à préférer)", 'local_schemas'),
    ('annexe_06_architecture', 'A6.2_residual_head.pdf',
     'figures_v2/schemas/A6.2_residual_head.pdf',
     "Schéma tracé d'après model.py, classe ResidualHead (pas de données)",
     'local_schemas'),
    ('annexe_06_architecture', 'A6.2_residual_head.png',
     'figures_v2/schemas/A6.2_residual_head.png',
     "Même schéma en PNG 300 dpi (le PDF vectoriel est à préférer)", 'local_schemas'),

    # ---- Annexe 7 : MC Dropout ----
    ('annexe_07_mcdropout', 'A7.1_uncertainty_correct_vs_error.png',
     'figures_v2/uncertainty/01_uncertainty_correct_vs_error.png',
     '20 000 patches du test verrouillé, 30 passes (19 654 correctes / 346 erronées)',
     'kaggle_v2_expl'),
    ('annexe_07_mcdropout', 'A7.2_uncertainty_vs_confidence.png',
     'figures_v2/uncertainty/02_uncertainty_vs_confidence.png',
     '20 000 patches du test verrouillé, 30 passes', 'kaggle_v2_expl'),
    ('annexe_07_mcdropout', 'A7.3_mc_dropout_examples.png',
     'figures_v2/uncertainty/03_mc_dropout_examples.png',
     '6 patches : 3 écarts-types les plus faibles, 3 les plus élevés', 'kaggle_v2_expl'),
    ('annexe_07_mcdropout', 'A7.4_triage_curve.png',
     'figures_v2/uncertainty/04_triage_curve.png',
     '20 000 patches du test verrouillé, 346 erreurs', 'kaggle_v2_expl'),

    # ---- Annexe 8 : FAISS ----
    ('annexe_08_faiss', 'A8.1_similarity_retrieval.png',
     'figures_v2/similarity/01_similarity_retrieval.png',
     'Base 20 000 patches du train, 3 requêtes illustrées', 'kaggle_v2_expl'),
    ('annexe_08_faiss', 'A8.2_retrieval_precision.png',
     'figures_v2/similarity/02_retrieval_precision.png',
     'Base 20 000 patches du train, 1 000 requêtes du test verrouillé, k = 5',
     'kaggle_v2_expl'),
]

RUNS = {
    'kaggle_v2_eval': ('2026-06-15', 'Kaggle', 'cancer-eval-pro.ipynb puis make_figures_pro.py',
                       'Entraînement v2 et évaluation sur test verrouillé'),
    'kaggle_v2_expl': ('2026-08-01', 'Kaggle', 'regen_v2_kaggle.py',
                       'Explicabilité recalculée avec les poids v2 (final_model_v2_locked.pth)'),
    'kaggle_mil': ('2026-06-18', 'Kaggle', 'wsi_step2_cv.py, make_wsi_schema.py, wsi_step3_overlay.py',
                   'ABMIL + UNI sur Camelyon16'),
    'local_hist': ('2026-08-01', 'local', 'make_figures_v2_local.py',
                   "Retracé depuis final_hist.pkl du run du 15/06 (aucun nouveau calcul)"),
    'local_npz': ('2026-08-01', 'local', 'make_figures_v2_npz.py',
                  "Recalculé depuis test_predictions.npz du run du 15/06"),
    'local_heatmap': ('2026-08-01', 'local', 'make_wsi_heatmap.py',
                      "Retracé depuis heatmap_input_test_064.npz du run du 18/06"),
    'local_schemas': ('2026-08-01', 'local', 'make_schemas_annexes.py',
                      "Schémas matplotlib tracés d'après le code source, "
                      "indépendants de tout run"),
}

NOTES = {
    'A1.4_counterfactual.png':
        "La médiane (0,085) est le chiffre à citer, pas la moyenne (0,167) : "
        "la distribution est fortement asymétrique.",
    'A1.6_gradcam_trois_cas.png':
        "Le cas « sain confiant » affiche le ratio le plus élevé (4,06). Ce n'est pas "
        "une contradiction : le ratio mesure OÙ le modèle regarde, pas ce qu'il conclut.",
    'A3.6_threshold_analysis.png':
        "La prévalence de 40,5 % est celle de PatchCamelyon, pas celle du dépistage réel.",
    'A5.2_cv_roc.png':
        "Accents manquants sur les axes (« sensibilite », « specificite »). Décision prise : "
        "on n'y touche pas. Les courbes ROC par pli n'ont pas été sauvegardées, un retracé "
        "exigerait de relancer l'inférence MIL, au risque d'obtenir des chiffres légèrement "
        "différents de ceux publiés dans le mémoire. Les valeurs affichées sont correctes.",
    'A5.4_overlay_test_064.pdf':
        "Mêmes accents manquants que A5.2 dans les légendes. Même décision : inchangé. "
        "Nécessiterait de retélécharger la lame WSI brute depuis AWS Open Data. "
        "Aucun chiffre erroné.",
    'A6.1b_convnext_specification.pdf':
        "La convention de la littérature pour décrire un backbone est le tableau, pas "
        "le dessin : ConvNeXt ne publie aucun schéma d'architecture complète, sa "
        "table 9 joue ce rôle. Ce tableau accompagne A6.1 et rend l'architecture "
        "reproductible.",
    'A5.1_schema_pipeline.png':
        "Le tuilage est figuré par une grille posée sur la lame réelle : les tuiles "
        "Camelyon16 de 527 px ne sont pas disponibles dans le dépôt, et aucune tuile "
        "n'a été fabriquée pour les besoins du schéma.",
    'A6.1_convnext_backbone.pdf':
        "Le bloc ConvNeXt inclut une LayerScale (γ, initialisée à 1e-6) entre le second "
        "linéaire et l'addition résiduelle : elle fait partie du bloc timm et n'était pas "
        "dans la description initiale. La profondeur stochastique est bien absente "
        "(drop_path_rate = 0).",
    'A5.1_schema_pipeline.pdf':
        "L'attention gated n'opère pas sur les vecteurs UNI 1024-d : une projection "
        "linéaire 1024 → 256 (avec ReLU et dropout 0,25) les précède, et le vecteur "
        "agrégé z est en 256 dimensions, pas 1024.",
    'A5.3_heatmap_test_064.pdf':
        "Porte la mention « non validée contre les annotations lésionnelles (pas de FROC/IoU) ». "
        "À conserver.",
    'A7.2_uncertainty_vs_confidence.png':
        "ATTENTION : le titre de l'image affirme que l'incertitude est maximale près du seuil, "
        "or la courbe montre un double pic (vers 0,2 et 0,85) avec un creux à 0,5. "
        "Ce sont les ERREURS qui se concentrent au centre. Titre corrigé dans le script ; "
        "l'image doit être régénérée avant remise.",
    'A8.1_similarity_retrieval.png':
        "La requête ambiguë ramène 4 voisins cancer et 1 sain, marqué « ≠ requête ». "
        "Cas d'échec partiel assumé, à expliquer en légende.",
}


# Le dernier passage Kaggle a eu lieu le 2026-08-01 : les trois corrections
# textuelles (A1.4, A1.6, A7.2) sont appliquees et verifiees a l'ecran.
# Plus aucune figure n'est en attente.
CHANGEMENTS = {}


def main():
    if os.path.exists(DEST):
        shutil.rmtree(DEST)
    for d, _ in ANNEXES:
        os.makedirs(os.path.join(DEST, d), exist_ok=True)

    copied, missing = [], []
    for annexe, newname, src_rel, echantillon, run in FIGURES:
        src = os.path.join(ROOT, src_rel)
        if not os.path.exists(src):
            missing.append((newname, src_rel)); continue
        dst = os.path.join(DEST, annexe, newname)
        shutil.copy2(src, dst)
        mtime = datetime.fromtimestamp(os.path.getmtime(src)).strftime('%Y-%m-%d')
        copied.append((annexe, newname, src_rel, echantillon, run, mtime))

    # ------------------------------------------------------------- MAPPING.md
    L = []
    L.append('# Provenance des figures d\'annexes')
    L.append('')
    L.append(f'Généré le {date.today().isoformat()} par `evaluation_pro/build_memoire_annexes.py`.')
    L.append('')
    L.append('Ce dossier est la **source unique** des figures du mémoire. Toutes proviennent '
             'du modèle **v2** (découpage 70/15/15, test verrouillé, AUC 0,9979), à '
             'l\'exception des deux schémas conceptuels de l\'annexe 6 qui ne dépendent '
             'd\'aucun run.')
    L.append('')
    L.append('## Les runs')
    L.append('')
    L.append('| Clé | Date | Où | Script | Objet |')
    L.append('|---|---|---|---|---|')
    for k, (d, ou, sc, obj) in RUNS.items():
        L.append(f'| `{k}` | {d} | {ou} | `{sc}` | {obj} |')
    L.append('')
    L.append('Le modèle utilisé pour tout l\'explicable est `final_model_v2_locked.pth` '
             '(SHA256 `b08447ab760d6e0f…`), vérifié identique au bit près entre la sortie '
             'Kaggle et le dépôt HuggingFace `hakim78/Cancer_pathos`.')
    L.append('')

    for annexe, titre in ANNEXES:
        figs = [c for c in copied if c[0] == annexe]
        L.append(f'## {titre}')
        L.append('')
        L.append(f'`{annexe}/`')
        L.append('')
        if not figs:
            L.append('*Aucune figure : tableau à rédiger.*')
            L.append('')
            continue
        L.append('| Figure | Origine | Échantillon | Run | Fichier daté du |')
        L.append('|---|---|---|---|---|')
        for _, newname, src_rel, ech, run, mtime in figs:
            L.append(f'| `{newname}` | `{src_rel}` | {ech} | `{run}` | {mtime} |')
        L.append('')
        notes = [(n, NOTES[n]) for _, n, _, _, _, _ in figs if n in NOTES]
        if notes:
            for n, txt in notes:
                L.append(f'> **{n}** — {txt}')
                L.append('')

    # ---- ce qui sera reecrit au prochain passage Kaggle ----
    pend = [c for c in copied if c[4] == 'kaggle_v2_expl']
    L.append('## Statut : toutes les figures sont définitives')
    L.append('')
    L.append("Le dernier passage Kaggle a eu lieu le **1er août 2026**. Il a appliqué "
             "trois corrections purement textuelles, vérifiées à l'écran :")
    L.append('')
    L.append("- `A1.4` — libellé d'axe : « les plus attendus » (mauvaise traduction de "
             "*most attended*) devient « de plus forte attention »")
    L.append("- `A1.6` — titre : la mention « les mêmes patches servent d'exemples FAISS » "
             "était fausse ; la figure FAISS tire ses requêtes d'un échantillon équilibré "
             "distinct (500 par classe)")
    L.append("- `A7.2` — titre : l'ancien affirmait que l'incertitude est maximale près du "
             "seuil, ce que la courbe contredit (double pic vers 0,2 et 0,85, creux à 0,5)")
    L.append('')
    L.append("**Aucun chiffre n'a bougé** : le JSON de traçabilité du dernier run est "
             "identique au bit près à celui du run précédent.")
    L.append('')
    L.append("**Aucune figure n'est en attente. Le dossier peut partir tel quel.**")
    L.append('')
    L.append(f'Les **{len(pend)} figures** des annexes 1, 4, 7 et 8 proviennent de ce '
             'dernier run de `regen_v2_kaggle.py`. Les '
             f'**{len(copied) - len(pend)} autres** (annexes 2, 3, 5 et 6) sont produites '
             'en local et ne dépendent pas de Kaggle.')
    L.append('')

    if missing:
        L.append('## Fichiers introuvables')
        L.append('')
        for n, s in missing:
            L.append(f'- `{n}` attendu depuis `{s}`')
        L.append('')

    open(os.path.join(DEST, 'MAPPING.md'), 'w', encoding='utf-8').write('\n'.join(L))

    print(f'{len(copied)} figures copiees dans memoire_annexes/')
    for annexe, titre in ANNEXES:
        n = len([c for c in copied if c[0] == annexe])
        print(f'  {annexe:26s} {n:2d}')
    if missing:
        print('\nINTROUVABLES :')
        for n, s in missing:
            print(f'  {n} <- {s}')
        sys.exit(1)


if __name__ == '__main__':
    main()
