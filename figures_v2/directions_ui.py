"""Genere la page des quatre directions visuelles pour Pathos Pro.

Meme ecran, memes textes reels, meme capture de tissu : seule la peau change.
"""
import io, os

B64 = open(r'C:\Users\willi\AppData\Local\Temp\claude'
           r'\c--Users-willi-Documents-CNN-Cancer-classification'
           r'\147866b1-a499-44c3-a4bc-fcfa4c91febf\scratchpad\tissu_b64.txt').read()

TETE = '''<title>Quatre directions Pathos Pro</title>
<style>
  :root { color-scheme: light; }
  body { background: #edecef; margin: 0; font-family: "Segoe UI", system-ui, sans-serif; color: #17181c; }
  header.page { padding: 26px 34px 4px; }
  header.page h1 { font-size: 24px; margin: 0 0 4px; }
  header.page p { margin: 0; color: #63616e; font-size: 14.5px; max-width: 78ch; }
  nav.choix { display: flex; gap: 8px; padding: 16px 34px; flex-wrap: wrap; position: sticky; top: 0; background: #edecefee; z-index: 50; }
  nav.choix button { font: 600 14px "Segoe UI"; padding: 9px 16px; border-radius: 999px; border: 1.5px solid #c9c5d6; background: #fff; cursor: pointer; }
  nav.choix button.actif { background: #17181c; color: #fff; border-color: #17181c; }
  .panneau { display: none; padding: 6px 34px 40px; }
  .panneau.actif { display: block; }
  .meta { display: flex; gap: 14px; align-items: baseline; margin: 6px 0 12px; flex-wrap: wrap; }
  .meta b { font-size: 17px; }
  .meta span { color: #63616e; font-size: 13.5px; }
  .pastilles { display: flex; gap: 6px; }
  .pastilles i { width: 18px; height: 18px; border-radius: 5px; display: inline-block; border: 1px solid rgba(0,0,0,.15); }
  .maquette { border-radius: 12px; overflow: hidden; box-shadow: 0 14px 40px rgba(20,16,40,.16); max-width: 1240px; }
  .app { display: grid; grid-template-rows: 44px 1fr; height: 640px; font-size: 12px; }
  .barre { display: flex; align-items: center; gap: 14px; padding: 0 14px; }
  .barre .marque { font-weight: 700; font-size: 13px; }
  .barre .onglets { display: flex; gap: 4px; }
  .barre .onglets span { padding: 5px 11px; border-radius: 7px; }
  .corps { display: grid; grid-template-columns: 200px 1fr 250px; min-height: 0; }
  .colg { padding: 10px; overflow: hidden; }
  .colg h4, .cold h5 { letter-spacing: .09em; }
  .colg h4 { margin: 2px 0 8px; font-size: 10.5px; }
  .colg li { list-style: none; padding: 7px 9px; border-radius: 7px; margin: 0 0 4px; display: flex; justify-content: space-between; }
  .colg ul { padding: 0; margin: 0; }
  .vue { position: relative; overflow: hidden; }
  .vue img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .vue .echelle { position: absolute; left: 12px; bottom: 12px; font-size: 10.5px; padding: 3px 8px; border-radius: 5px; }
  .vue .zooms { position: absolute; right: 12px; bottom: 12px; display: flex; gap: 4px; }
  .vue .zooms b { font-size: 10px; padding: 3px 7px; border-radius: 5px; font-weight: 600; }
  .vue .alerte { position: absolute; left: 12px; top: 12px; right: 34%; font-size: 10.5px; padding: 7px 10px; border-radius: 7px; }
  .cold { padding: 10px; display: flex; flex-direction: column; gap: 9px; overflow: hidden; }
  .carte { border-radius: 9px; padding: 10px 11px; }
  .carte h5 { margin: 0 0 5px; font-size: 10px; }
  .score { font-size: 21px; font-weight: 700; line-height: 1.1; }
  .score small { display: block; font-size: 10.5px; font-weight: 400; margin-top: 3px; }
  .cta { text-align: center; font-weight: 600; border-radius: 8px; padding: 9px; font-size: 12px; }
  .limite { font-size: 10.5px; padding: 4px 0; margin: 0; }
  .apropos { margin-top: 10px; color: #63616e; font-size: 13.5px; max-width: 78ch; }
</style>
<header class="page">
  <h1>Le m\u00eame \u00e9cran, quatre directions</h1>
  <p>Tout est r\u00e9el : les textes de l\u2019interface, la conclusion de la lame de d\u00e9mo, la capture de tissu. Seule la peau change. Compare, puis dis-moi la lettre de celle qui te parle, ou ce qui cloche dans la plus proche.</p>
</header>
<nav class="choix" id="choix"></nav>
'''

DIRECTIONS = [
 dict(cle='A', nom='Produit clair, couleurs du deck', ambiance='Paige, Linear : blanc, violet, ombres douces',
      fond='#F2F2F2', panneau='#FFFFFF', bloc='#F7F6FA', texte='#121417', second='#6B6676',
      accent='#5B3FB8', accent_txt='#FFFFFF', bord='#E4E1EC', succes='#2E7D4F', alerte='#B9720F',
      barre_fond='#FFFFFF', ombre='0 1px 3px rgba(18,20,23,.07)',
      apropos='La plus coh\u00e9rente avec ta soutenance : m\u00eames couleurs que tes sch\u00e9mas et vignettes. Le violet ne sert qu\u2019aux actions et \u00e0 la s\u00e9lection, tout le reste est neutre.'),
 dict(cle='B', nom='Sombre premium, accent violet', ambiance='OLED, lueur discr\u00e8te, contraste \u00e9lev\u00e9',
      fond='#0B0D12', panneau='#12151D', bloc='#191D28', texte='#EAEAF2', second='#9BA0B4',
      accent='#8B6FF5', accent_txt='#0B0D12', bord='#252A38', succes='#5CC489', alerte='#E0A63C',
      barre_fond='#0E1117', ombre='0 0 0 1px #252A38',
      apropos='La continuit\u00e9 de l\u2019existant, en mont\u00e9e de gamme : m\u00eame monde sombre, mais l\u2019accent passe au violet du deck et la hi\u00e9rarchie devient plus franche.'),
 dict(cle='C', nom='Laboratoire clair, utilitaire', ambiance='QuPath, ASAP : gris neutres, dense, sans effet',
      fond='#E9ECEF', panneau='#F7F8F9', bloc='#FFFFFF', texte='#1F2933', second='#5F6B76',
      accent='#1867C0', accent_txt='#FFFFFF', bord='#D2D8DE', succes='#2F7A4E', alerte='#A8690D',
      barre_fond='#F0F2F4', ombre='inset 0 0 0 1px #D2D8DE',
      apropos='La plus proche des outils que les pathologistes connaissent, QuPath et ASAP : dense, mat, z\u00e9ro d\u00e9coration. Cr\u00e9dible en laboratoire, moins \u00ab produit \u00bb.'),
 dict(cle='D', nom='Scientifique p\u00e9trole', ambiance='Blanc cass\u00e9, encre profonde, teal',
      fond='#FAFAF7', panneau='#FFFFFF', bloc='#F4F5F1', texte='#132321', second='#5D6B67',
      accent='#0E7C6B', accent_txt='#FFFFFF', bord='#E2E5DE', succes='#2F7A4E', alerte='#B9720F',
      barre_fond='#FFFFFF', ombre='0 1px 2px rgba(19,35,33,.08)',
      apropos='Une identit\u00e9 \u00e0 part : blanc cass\u00e9 chaud et p\u00e9trole, registre scientifique et \u00e9ditorial. Se d\u00e9marque des concurrents violets et bleus.'),
]


def maquette(d):
    return f'''
<section class="panneau" id="p{d["cle"]}">
  <div class="meta">
    <b>{d["cle"]} \u00b7 {d["nom"]}</b><span>{d["ambiance"]}</span>
    <span class="pastilles"><i style="background:{d["fond"]}"></i><i style="background:{d["panneau"]}"></i><i style="background:{d["accent"]}"></i><i style="background:{d["texte"]}"></i></span>
  </div>
  <div class="maquette" style="background:{d["fond"]}">
   <div class="app">
    <div class="barre" style="background:{d["barre_fond"]};color:{d["texte"]};border-bottom:1px solid {d["bord"]}">
      <span class="marque">Pathos Pro</span>
      <span class="onglets">
        <span style="color:{d["second"]}">Cas</span>
        <span style="background:{d["accent"]};color:{d["accent_txt"]}">Lame</span>
        <span style="color:{d["second"]}">R\u00e9glages</span>
      </span>
      <span style="color:{d["second"]}">BR24-0001 \u00b7 P1 \u00b7 H&E</span>
      <span style="margin-left:auto;color:{d["second"]}">1 / 8</span>
      <span style="border:1px solid {d["bord"]};border-radius:999px;padding:3px 9px;color:{d["second"]}">mod\u00e8le b08447a</span>
    </div>
    <div class="corps">
      <aside class="colg" style="background:{d["panneau"]};border-right:1px solid {d["bord"]}">
        <h4 style="color:{d["second"]}">LISTE DE TRAVAIL</h4>
        <ul style="color:{d["texte"]}">
          <li style="background:{d["bloc"]}">P1 \u00b7 H&E <span style="color:{d["succes"]}">\u2713</span></li>
          <li style="background:{d["accent"]}1a;box-shadow:inset 2.5px 0 0 {d["accent"]}">P1 \u00b7 HER2</li>
          <li>P2 \u00b7 ER <span style="color:{d["second"]}">\u2014</span></li>
          <li>lame_native.tif</li>
        </ul>
        <h4 style="color:{d["second"]};margin-top:12px">LIMITES D\u00c9CLAR\u00c9ES</h4>
        <div style="color:{d["second"]}">
          <p class="limite" style="border-top:1px solid {d["bord"]}">\u2023 Valid\u00e9 sur ganglion sentinelle, pas sur curage</p>
          <p class="limite" style="border-top:1px solid {d["bord"]}">\u2023 Les cellules isol\u00e9es sont mal d\u00e9tect\u00e9es</p>
          <p class="limite" style="border-top:1px solid {d["bord"]}">\u2023 Performance auto-d\u00e9clar\u00e9e</p>
        </div>
      </aside>
      <div class="vue" style="background:#0a0a0c">
        <img alt="lame de d\u00e9monstration" src="data:image/jpeg;base64,{B64}">
        <div class="alerte" style="background:{d["alerte"]}e6;color:#fff">Balayage en deux passes : 11 % des tuiles \u00e9vit\u00e9es, parce que 43 % des tuiles de rep\u00e9rage ont \u00e9t\u00e9 signal\u00e9es.</div>
        <div class="echelle" style="background:#000a;color:#fff">\u2014\u2014 84 \u00b5m</div>
        <div class="zooms">
          <b style="background:#000a;color:#fff">1\u00d7</b><b style="background:#000a;color:#fff">2\u00d7</b>
          <b style="background:{d["accent"]};color:{d["accent_txt"]}">4\u00d7</b>
          <b style="background:#000a;color:#fff">8\u00d7</b>
        </div>
      </div>
      <aside class="cold" style="background:{d["panneau"]};border-left:1px solid {d["bord"]}">
        <div class="carte" style="background:{d["bloc"]};box-shadow:{d["ombre"]}">
          <h5 style="color:{d["second"]}">CONCLUSION</h5>
          <div class="score" style="color:{d["texte"]}">0,28 mm
            <small style="color:{d["second"]}">microm\u00e9tastase \u00b7 l\u00e9sion la plus \u00e9tendue sur 7 r\u00e9gions</small>
          </div>
        </div>
        <div class="carte" style="background:{d["bloc"]};box-shadow:{d["ombre"]}">
          <h5 style="color:{d["second"]}">COUCHES \u00b7 raccourci A</h5>
          <div style="color:{d["texte"]}">\u2611 Suspect &nbsp;&nbsp; \u2611 \u00c0 relire</div>
          <div style="height:4px;border-radius:2px;background:{d["bord"]};margin-top:8px"><div style="width:55%;height:4px;border-radius:2px;background:{d["accent"]}"></div></div>
        </div>
        <div class="carte" style="background:{d["bloc"]};box-shadow:{d["ombre"]}">
          <h5 style="color:{d["second"]}">INCERTITUDE</h5>
          <div style="color:{d["texte"]}">3 tuiles remont\u00e9es <span style="color:{d["alerte"]}">\u25cf ind\u00e9cis</span></div>
        </div>
        <div class="cta" style="background:{d["accent"]};color:{d["accent_txt"]}">Enregistrer la d\u00e9cision</div>
        <p style="color:{d["second"]};font-size:10px;margin:2px 0 0">Outil de second regard non contraignant. Le pathologiste valide et signe.</p>
      </aside>
    </div>
   </div>
  </div>
  <p class="apropos">{d["apropos"]}</p>
</section>'''


PIED = '''
<script>
  const nav = document.getElementById('choix');
  for (const p of document.querySelectorAll('.panneau')) {
    const b = document.createElement('button');
    b.textContent = p.querySelector('.meta b').textContent;
    b.onclick = () => {
      document.querySelectorAll('.panneau').forEach(x => x.classList.remove('actif'));
      nav.querySelectorAll('button').forEach(x => x.classList.remove('actif'));
      p.classList.add('actif'); b.classList.add('actif');
    };
    nav.appendChild(b);
  }
  nav.querySelector('button').click();
</script>
'''

sortie = TETE + ''.join(maquette(d) for d in DIRECTIONS) + PIED
io.open('figures_v2/directions_ui.html', 'w', encoding='utf-8').write(sortie)
print('ecrit', os.path.getsize('figures_v2/directions_ui.html') // 1024, 'Ko')
