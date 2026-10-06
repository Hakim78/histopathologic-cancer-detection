"""Telechargement par plages paralleles des lames CAMELYON17 depuis AWS Open Data.

Pourquoi ce script plutot qu'un simple curl : le seau est en us-west-2 et la latence
transatlantique plafonne une connexion unique a environ 85 Ko/s, mesure le 26 aout 2026.
Six connexions simultanees sur des plages disjointes montent a 280 Ko/s. Le gain vient
de la latence, pas de la bande passante : chaque connexion passe l'essentiel de son
temps a attendre l'aller-retour.

Contrainte de la machine : 17 Go libres pour des lames de 2 a 4 Go. Le script verifie
l'espace avant chaque lame et refuse de commencer s'il ne reste pas de quoi la poser.
Le flux prevu est : telecharger, extraire les tuiles, effacer la lame, recommencer.
"""
import argparse
import hashlib
import os
import shutil
import sys
import threading
import time
import urllib.request

BASE = 'https://camelyon-dataset.s3.us-west-2.amazonaws.com/CAMELYON17/images'

# Au dela de huit connexions le gain s'aplatit et le risque d'etranglement augmente.
CONNEXIONS = 6

# Marge laissee libre sur le disque apres ecriture, en octets. En dessous, Windows et
# les outils d'analyse deviennent instables.
MARGE_DISQUE = 3 * 1024 ** 3


def taille_distante(url):
    requete = urllib.request.Request(url, method='HEAD')
    with urllib.request.urlopen(requete, timeout=60) as reponse:
        return int(reponse.headers['Content-Length'])


def _plage(url, debut, fin, destination, index, progres, verrou, tentatives=15):
    """Telecharge une plage et l'ecrit a sa position, en verifiant qu'elle est entiere.

    Le piege que ce code evite, et dans lequel sa premiere version est tombee : le
    fichier est pre-alloue par truncate(), donc rempli de zeros. Si une connexion se
    ferme avant la fin de sa plage, read() renvoie une chaine vide et la boucle s'arrete
    SANS erreur, laissant des zeros dans l'intervalle manquant. La taille finale reste
    exacte puisqu'elle vient de la pre-allocation : un controle de taille ne detecte
    rien. Le fichier parait complet et OpenSlide echoue plus tard sur
    « Not a JPEG file: starts with 0x00 0x00 ».

    On compte donc les octets reellement ecrits et on reprend la plage la ou elle s'est
    arretee, jusqu'a ce qu'elle soit complete.
    """
    attendu = fin - debut + 1
    ecrit = 0
    tampon = 1 << 20
    for tentative in range(tentatives):
        if ecrit >= attendu:
            break
        requete = urllib.request.Request(
            url, headers={'Range': f'bytes={debut + ecrit}-{fin}'})
        try:
            with urllib.request.urlopen(requete, timeout=300) as reponse:
                with open(destination, 'r+b') as fichier:
                    fichier.seek(debut + ecrit)
                    while True:
                        morceau = reponse.read(tampon)
                        if not morceau:
                            break
                        fichier.write(morceau)
                        ecrit += len(morceau)
                        with verrou:
                            progres[index] += len(morceau)
        except Exception as erreur:                 # coupure, delai, reinitialisation
            if tentative == tentatives - 1:
                raise
            time.sleep(2 * (tentative + 1))
        if ecrit < attendu and tentative < tentatives - 1:
            time.sleep(1)

    if ecrit != attendu:
        raise RuntimeError(
            f"Plage {index} incomplete : {ecrit} octets ecrits sur {attendu} attendus "
            f"apres {tentatives} tentatives. Le fichier contient des zeros.")


def verifier_md5(chemin, attendu, tampon=1 << 22):
    """Compare l'empreinte du fichier a celle publiee par les organisateurs.

    C'est le seul controle qui vaille : la taille ne prouve rien sur un fichier
    pre-alloue, et un TIFF corrompu s'ouvre souvent sans se plaindre.
    """
    somme = hashlib.md5()
    with open(chemin, 'rb') as fichier:
        for bloc in iter(lambda: fichier.read(tampon), b''):
            somme.update(bloc)
    obtenu = somme.hexdigest()
    return obtenu == attendu, obtenu


def sommes_officielles(dossier):
    """Empreintes MD5 publiees par CAMELYON17, indexees par nom de lame."""
    chemin = os.path.join(os.path.dirname(dossier.rstrip('/\\')), 'checksums.md5')
    if not os.path.exists(chemin):
        return {}
    sommes = {}
    with open(chemin, encoding='utf-8', errors='replace') as fichier:
        for ligne in fichier:
            morceaux = ligne.split()
            if len(morceaux) == 2 and morceaux[1].startswith('*images/'):
                nom = os.path.basename(morceaux[1]).replace('.tif', '')
                sommes[nom] = morceaux[0]
    return sommes


def telecharger(nom, dossier, connexions=CONNEXIONS):
    url = f"{BASE}/{nom}.tif"
    destination = os.path.join(dossier, f"{nom}.tif")
    os.makedirs(dossier, exist_ok=True)

    total = taille_distante(url)
    libre = shutil.disk_usage(dossier).free
    if libre < total + MARGE_DISQUE:
        raise RuntimeError(
            f"Espace insuffisant : {libre / 1024**3:.1f} Go libres, il en faut "
            f"{(total + MARGE_DISQUE) / 1024**3:.1f} pour {nom} plus la marge.")

    # Ne JAMAIS conclure d'une taille qu'un fichier est complet : c'est l'erreur qui a
    # produit deux lames corrompues le 26 aout 2026. Un fichier pre-alloue a toujours
    # la bonne taille, meme s'il ne contient que des zeros. On verifie l'empreinte.
    sommes = sommes_officielles(dossier)
    if os.path.exists(destination) and os.path.getsize(destination) == total:
        if nom in sommes:
            conforme, _ = verifier_md5(destination, sommes[nom])
            if conforme:
                print(f"  {nom} deja present et MD5 conforme, ignore.")
                return destination
            print(f"  {nom} present mais MD5 incorrect : retelechargement.")
        else:
            print(f"  {nom} present, empreinte inconnue : retelechargement par "
                  f"precaution.")

    print(f"  {nom} : {total / 1024**3:.2f} Go sur {connexions} connexions")
    with open(destination, 'wb') as fichier:      # pre-alloue le fichier
        fichier.truncate(total)

    bloc = total // connexions
    progres = [0] * connexions
    echecs = [None] * connexions
    verrou = threading.Lock()

    def travail(i, debut, fin):
        try:
            _plage(url, debut, fin, destination, i, progres, verrou)
        except Exception as erreur:                 # remonte au fil principal
            echecs[i] = f"plage {i} ({debut}-{fin}) : {erreur}"

    fils = []
    for i in range(connexions):
        debut = i * bloc
        fin = total - 1 if i == connexions - 1 else debut + bloc - 1
        fil = threading.Thread(target=travail, args=(i, debut, fin), daemon=True)
        fil.start()
        fils.append(fil)

    depart = time.time()
    while any(f.is_alive() for f in fils):
        time.sleep(5)
        fait = sum(progres)
        ecoule = time.time() - depart
        debit = fait / ecoule if ecoule else 0
        reste = (total - fait) / debit if debit else 0
        sys.stdout.write(
            f"\r    {fait / 1024**3:5.2f} / {total / 1024**3:.2f} Go  "
            f"{100 * fait / total:5.1f} %  {debit / 1024:6.0f} Ko/s  "
            f"reste {reste / 60:5.1f} min   ")
        sys.stdout.flush()
    for fil in fils:
        fil.join()

    erreurs = [e for e in echecs if e]
    if erreurs:
        # RuntimeError et non SystemExit : une chaine de traitement doit pouvoir
        # attraper cet echec et passer a la lame suivante. SystemExit derive de
        # BaseException, donc `except Exception` ne le voit pas et le programme
        # entier s'arrete : c'est ce qui a interrompu la chaine le 27 aout 2026.
        if os.path.exists(destination):
            os.remove(destination)
        raise RuntimeError(f"{nom} : {len(erreurs)} plage(s) en echec. " + erreurs[0])

    reel = os.path.getsize(destination)
    print(f"\r    telecharge : {reel / 1024**3:.2f} Go en "
          f"{(time.time() - depart) / 60:.1f} min" + ' ' * 25)

    # La taille ne prouve rien sur un fichier pre-alloue. Seule l'empreinte le fait.
    sommes = sommes_officielles(dossier)
    if nom in sommes:
        print(f"    verification MD5...", end='\r')
        conforme, obtenu = verifier_md5(destination, sommes[nom])
        if not conforme:
            os.remove(destination)
            raise SystemExit(
                f"{nom} : empreinte MD5 incorrecte.\n"
                f"      attendue {sommes[nom]}\n      obtenue  {obtenu}\n"
                f"      Fichier efface. Relancer le telechargement.")
        print(f"    MD5 conforme : {obtenu}" + ' ' * 20)
    else:
        print(f"    ATTENTION : aucune empreinte connue pour {nom}. "
              f"Telecharger CAMELYON17/checksums.md5 pour pouvoir verifier.")
    return destination


if __name__ == '__main__':
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument('lames', nargs='+',
                         help='noms sans extension, ex. patient_072_node_0')
    parseur.add_argument('--dossier', default='donnees/camelyon17/lames')
    parseur.add_argument('--connexions', type=int, default=CONNEXIONS)
    args = parseur.parse_args()

    for nom in args.lames:
        telecharger(nom, args.dossier, args.connexions)
