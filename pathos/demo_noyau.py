"""
Verification de bout en bout du noyau, sur des donnees reelles du depot.

Enchaine : ouverture de lame, tuilage, filtrage du tissu, calibration de coloration,
inference avec TTA et Monte Carlo Dropout, journalisation, decision humaine, piste
d'audit. Chaque etape imprime ce qu'elle a reellement fait.

Usage :  py -3.12 -m pathos.demo_noyau [chemin_lame_ou_dossier]
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathos import DESTINATION_USAGE, __version__, coloration, inference, journal, lame, modele, tuilage  # noqa: E402


def separateur(titre):
    print(f"\n{'=' * 62}\n {titre}\n{'=' * 62}")


def main(chemin=None):
    racine = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    chemin = chemin or os.path.join(racine, 'blender_scenes', 'tex')

    separateur("1. Ouverture de la lame")
    source = lame.ouvrir(chemin)
    resume = source.resume()
    for cle, valeur in resume.items():
        print(f"  {cle:20s} {valeur}")
    if isinstance(source, lame.DossierTuiles):
        print("  [!] Dossier de tuiles : la grille est une commodite d'affichage,")
        print("      elle ne restitue pas la topographie reelle de la lame.")
    sensibles = source.metadonnees_sensibles()
    print(f"  metadonnees sensibles : {sensibles if sensibles else 'aucune detectee'}")

    separateur("2. Tuilage et filtrage du tissu")
    t0 = time.perf_counter()
    tuiles, rapport_tuilage = tuilage.tuiler(source, cote=96, pas=192, maximum=120)
    print(f"  duree : {time.perf_counter() - t0:.1f} s")
    for cle, valeur in rapport_tuilage.resume().items():
        if cle != 'alertes':
            print(f"  {cle:24s} {valeur}")
    for alerte in rapport_tuilage.alertes:
        print(f"  [ALERTE] {alerte}")
    if not tuiles:
        print("  Aucune tuile exploitable : arret.")
        return 1

    separateur("3. Calibration de la coloration")
    reference = None
    infos_coloration = None
    try:
        mosaique = tuilage.mosaique_calibration(source, tuiles, nombre=200)
        he, max_c = coloration.estimer_matrice(mosaique)
        reference = (he, max_c)
        ratio = coloration.qualite_ratio_he(mosaique, he)
        infos_coloration = {
            'methode': 'macenko',
            'estimee_sur': 'mosaique de 200 tuiles de cette lame',
            'ratio_he': round(ratio, 4),
        }
        print(f"  matrice estimee sur {mosaique.shape[0]:,} pixels")
        print(f"  hematoxyline {he[:, 0].round(4)}")
        print(f"  eosine       {he[:, 1].round(4)}")
        print(f"  ratio H:E    {ratio:.3f}   (intervalle expert : 0,94 a 0,99)")
    except coloration.ReferenceInstable as erreur:
        print(f"  [!] {erreur}")
        print("      Inference sans normalisation : chaque prediction le signalera.")

    separateur("4. Chargement du modele")
    t0 = time.perf_counter()
    reseau, infos_modele = modele.charger()
    print(f"  charge en {time.perf_counter() - t0:.1f} s depuis")
    print(f"    {os.path.relpath(infos_modele['chemin'], racine)}")
    print(f"  {infos_modele['tenseurs']} tenseurs | "
          f"{infos_modele['parametres_total']:,} parametres")
    print(f"  backbone {infos_modele['parametres_backbone']:,} | "
          f"tete {infos_modele['parametres_tete']:,}")
    coherence = infos_modele['coherence']
    print(f"  conformite aux chiffres du memoire : "
          f"{'OUI' if coherence['conforme'] else 'NON : ' + '; '.join(coherence['ecarts'])}")

    separateur("5. Inference : TTA x5 + Monte Carlo Dropout x30")
    moteur = inference.MoteurLocal(reseau, lot=16)
    predictions, rapport_inference = inference.analyser_lame(
        source, tuiles, moteur, reference=reference)
    for cle, valeur in rapport_inference.resume().items():
        if cle != 'parametres':
            print(f"  {cle:22s} {valeur}")
    print(f"  parametres : {rapport_inference.resume()['parametres']}")

    probabilites = sorted(p.probabilite for p in predictions)
    mediane = probabilites[len(probabilites) // 2]
    print(f"\n  probabilites : min {probabilites[0]:.4f} | mediane {mediane:.4f} "
          f"| max {probabilites[-1]:.4f}")
    incertitudes = [p.incertitude for p in predictions]
    print(f"  incertitudes : min {min(incertitudes):.4f} | "
          f"moyenne {sum(incertitudes) / len(incertitudes):.4f} | "
          f"max {max(incertitudes):.4f}")

    signalees = [p for p in predictions if p.a_relire]
    print(f"\n  {len(signalees)} tuile(s) signalee(s) pour relecture "
          f"({len(signalees) / len(predictions):.1%})")
    for prediction in signalees[:3]:
        print(f"    p={prediction.probabilite:.4f}  {prediction.motif_relecture}")

    separateur("6. Journal d'audit")
    chemin_journal = os.path.join(racine, 'journal', 'pathos_audit.db')
    with journal.Journal(chemin_journal) as registre:
        empreinte = journal.empreinte_modele(infos_modele['chemin'])
        analyse_id = registre.enregistrer_analyse(
            source, rapport_tuilage, rapport_inference, predictions, tuiles,
            empreinte_modele=empreinte, version_logiciel=__version__,
            coloration=infos_coloration, operateur='demonstration')
        print(f"  analyse #{analyse_id} enregistree | empreinte modele {empreinte}")

        etat = registre.piste_audit(analyse_id)
        print(f"  predictions enregistrees : {etat['predictions_total']} "
              f"dont {etat['predictions_a_relire']} a relire")
        print(f"  decision humaine : {'ABSENTE' if etat['sans_decision'] else 'presente'}")

        # Sans cette etape, l'analyse reste un calcul : elle ne devient un acte que
        # lorsqu'un praticien se prononce.
        registre.enregistrer_decision(
            analyse_id, issue='confirmee',
            commentaire="Verification de bout en bout, aucune valeur clinique.",
            assistance_active=True, duree_lecture_s=42.0, operateur='demonstration')
        print("  decision enregistree : confirmee")

        print("\n  statistiques du journal :")
        for cle, valeur in registre.statistiques().items():
            print(f"    {cle:26s} {valeur}")

    separateur("Destination d'usage")
    print(f"  {DESTINATION_USAGE}")
    source.fermer()
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else None))
