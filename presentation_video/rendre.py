"""Rend reel.html en vidéo, image par image, dans un navigateur sans tête.

  py -3.12 rendre.py --apercu 1.5 5 9 12.5 17 19.5 23 25.5 28 29.5   # images de contrôle (PNG)
  py -3.12 rendre.py --film                                           # pathos_pro_architecture_30s.mp4

Le film est une fonction pure du temps (window.renderAt) : chaque image est calculée à son instant
exact, puis envoyée à ffmpeg. Aucune capture d'écran en temps réel, donc aucune image sautée.
"""
import argparse
import base64
import os
import shutil
import subprocess
import time

from playwright.sync_api import sync_playwright

ICI = os.path.dirname(os.path.abspath(__file__))
PAGE = 'file:///' + os.path.join(ICI, 'reel.html').replace('\\', '/') + '#rendu'
SORTIE = os.path.join(ICI, 'pathos_pro_architecture_30s.mp4')


def ouvrir(p):
    for options in ({}, {'channel': 'chrome'}, {'channel': 'msedge'}):
        try:
            return p.chromium.launch(headless=True, args=['--force-color-profile=srgb'], **options)
        except Exception as erreur:
            print('navigateur indisponible :', options or 'chromium', str(erreur)[:80])
    raise SystemExit('aucun navigateur utilisable')


def main():
    analyseur = argparse.ArgumentParser()
    analyseur.add_argument('--apercu', nargs='*', type=float)
    analyseur.add_argument('--film', action='store_true')
    analyseur.add_argument('--ips', type=int, default=60)
    arguments = analyseur.parse_args()
    with sync_playwright() as p:
        navigateur = ouvrir(p)
        page = navigateur.new_page(viewport={'width': 1920, 'height': 1080}, device_scale_factor=1)
        page.goto(PAGE)
        page.wait_for_function('window.PRET === true')
        duree = page.evaluate('window.DUREE')
        if arguments.apercu:
            os.makedirs(os.path.join(ICI, 'apercus'), exist_ok=True)
            for t in arguments.apercu:
                page.evaluate(f'window.renderAt({t})')
                chemin = os.path.join(ICI, 'apercus', f't{t:05.2f}.png'.replace('.', '_', 1))
                page.screenshot(path=chemin)
                print('aperçu', chemin)
        if arguments.film:
            ffmpeg = shutil.which('ffmpeg') or r'C:\ffmpeg-7.1.1-essentials_build\bin\ffmpeg.exe'
            n = int(duree * arguments.ips)
            encodeur = subprocess.Popen(
                [ffmpeg, '-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', str(arguments.ips), '-c:v', 'mjpeg',
                 '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '15', '-pix_fmt', 'yuv420p',
                 '-movflags', '+faststart', SORTIE], stdin=subprocess.PIPE)
            debut = time.time()
            for i in range(n):
                donnees = page.evaluate(
                    f"(window.renderAt({i / arguments.ips}), document.getElementById('c').toDataURL('image/jpeg', 0.97))")
                encodeur.stdin.write(base64.b64decode(donnees.split(',', 1)[1]))
                if i % 120 == 0:
                    print(f'image {i}/{n}, {time.time() - debut:.0f} s', flush=True)
            encodeur.stdin.close()
            encodeur.wait()
            print(f'film écrit : {SORTIE} ({os.path.getsize(SORTIE) / 1e6:.1f} Mo, {n} images, {time.time() - debut:.0f} s)')
        navigateur.close()


if __name__ == '__main__':
    main()
