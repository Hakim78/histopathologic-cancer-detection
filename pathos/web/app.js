/*
  Pathos Pro — logique d'interface.

  Trois regles y sont implementees comme des contraintes, pas comme des options :

  1. L'assistance ne s'affiche pas avant que le praticien ait pose son impression.
     Paige impose une activation explicite apres examen complet ; Ibex n'analyse que
     des cas deja signes. Afficher la carte de chaleur a l'ouverture contredirait les
     deux seuls parcours autorises par la FDA, et exposerait au biais d'ancrage mesure
     par Kiani et al. : un modele errone divise par quatre les chances d'un diagnostic
     correct.

  2. Les couches disparaissent d'une touche. Formulation des deux notices :
     « to allow unobstructed re-examination ».

  3. Toute carte de chaleur affichee porte une legende nommant la couche active et son
     echelle. Chez Ibex la meme palette encode tantot une probabilite, tantot une classe.

  Aucune dependance externe : le logiciel doit tourner hors ligne.
*/
'use strict';

const etat = {
  lames: [],
  index: -1,
  lame: null,
  infos: null,
  analyse: null,
  vue: { x: 0, y: 0, echelle: 1 },     // x, y en coordonnees lame ; echelle = px ecran / px lame
  couchesVisibles: true,
  mode: 'heatmap',
  opacite: 0.5,
  attenuation: true,   // attenuer le hors-region plutot que coloriser
  rotation: 0,         // degres, affichage seul : les donnees restent droites
  assistanceActive: false,
  ouvertureLame: null,                 // horodatage, pour mesurer la duree de lecture
};

const toile = document.getElementById('toile');
const contexte = toile.getContext('2d');
const PALIERS = [1, 2, 4, 8, 16];

/* Une couleur par palier de grossissement, reportee dans l'indicateur. Convention
   relevee chez Paige et documentee chez Philips sous le nom de « viewing trail ».
   Elle donne un repere permanent qui ne demande pas de lire une valeur. */
const COULEUR_PALIER = { 1: '#e8e8e8', 2: '#9a9a3a', 4: '#d94a4a',
                         8: '#e5c454', 16: '#4fa96a' };
let imageCourante = null;
let minuterieRendu = null;

/* Un canevas dimensionne en pixels CSS est etire par le navigateur sur un ecran a
   forte densite : le tissu apparait flou, et un noyau de 8 micrometres devient une
   tache. La surface de dessin est donc portee a la densite reelle, et toute
   coordonnee de souris — exprimee en pixels CSS — y est convertie. */
const ratioPixel = () => window.devicePixelRatio || 1;

const $ = (id) => document.getElementById(id);
const nombre = (v, d = 2) => v.toFixed(d).replace('.', ',');

async function api(chemin, options) {
  const reponse = await fetch(chemin, options);
  if (!reponse.ok) {
    const detail = await reponse.json().catch(() => ({}));
    throw new Error(detail.detail || `${reponse.status} sur ${chemin}`);
  }
  return reponse.json();
}

// ---------------------------------------------------------------- demarrage

/* L'accueil est bloquant : aucune lame ne s'ouvre avant que le praticien se soit
   declare. C'est la seule facon d'avoir un journal qui nomme la bonne personne sur un
   poste partage — jusqu'ici il enregistrait le compte Windows ouvert. */
async function ouvrirAccueil() {
  const info = await api('/api/accueil');
  $('accueil-cas').textContent = info.cas;
  $('accueil-lames').textContent = info.lames;
  $('accueil-incomplets').textContent = info.cas_incomplets;
  $('accueil-incomplets').classList.toggle('alerte', info.cas_incomplets > 0);
  $('accueil-systeme').textContent =
    `A defaut, le journal enregistrerait le compte du poste : ${info.operateur_systeme}.`;
  $('accueil-modele').textContent = info.modele.parametres
    ? `Modele ${info.modele.empreinte} — `
      + `${info.modele.parametres.toLocaleString('fr')} parametres, `
      + `${info.modele.conforme ? 'conforme' : 'ECART'} aux valeurs publiees.`
    : 'Modele non charge.';
  $('accueil-usage').textContent = info.destination_usage;
  $('accueil-operateur').focus();

  return new Promise((resoudre) => {
    $('accueil-session').onsubmit = async (evenement) => {
      evenement.preventDefault();
      try {
        await api('/api/session', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            operateur: $('accueil-operateur').value,
            fonction: $('accueil-fonction').value,
          }),
        });
      } catch (erreur) {
        $('accueil-systeme').textContent = erreur.message;
        return;
      }
      $('accueil').hidden = true;
      resoudre();
    };
  });
}

async function demarrer() {
  await ouvrirAccueil();

  const infos = await api('/api/etat');
  $('destination-usage').textContent = infos.destination_usage;

  const pastille = $('etat-modele');
  const conforme = infos.modele.conformite && infos.modele.conformite.conforme;
  pastille.textContent = infos.modele.charge
    ? `modele ${infos.modele.empreinte}` : 'modele absent';
  pastille.classList.add(conforme ? 'conforme' : 'ecart');
  pastille.title = conforme
    ? `${infos.modele.parametres.toLocaleString('fr')} parametres, conforme aux valeurs publiees`
    : `Ecarts : ${(infos.modele.conformite?.ecarts || []).join(' ; ')}`;

  const { cas } = await api('/api/cas');
  etat.cas = await Promise.all(cas.map(async (resume) => {
    if (resume.lames <= 1) {
      return Object.assign({}, resume, {
        feuilles: [{ nom: resume.identifiant, libelle: resume.identifiant,
                     analysee: false, signification: null }],
      });
    }
    const detail = await api(`/api/cas/${encodeURIComponent(resume.identifiant)}`);
    const feuilles = [];
    detail.arborescence.forEach((prelevement) => {
      prelevement.lames.forEach((feuille) => {
        feuilles.push({
          nom: `${resume.identifiant}/${feuille.fichier}`,
          libelle: `P${prelevement.numero} · ${feuille.libelle}`,
          analysee: feuille.analysee,
          signification: feuille.signification,
        });
      });
    });
    return Object.assign({}, resume, { feuilles });
  }));
  etat.lames = etat.cas.flatMap((dossier) => dossier.feuilles);

  await chargerLimites();
  installerMesure();
  peuplerListeLames();
  if (etat.lames.length) ouvrirLame(0);
}

function peuplerListeLames() {
  const liste = $('liste-lames');
  liste.innerHTML = '';
  let index = 0;

  etat.cas.forEach((dossier) => {
    /* Un cas d'une seule lame reste une ligne simple : coiffer chaque lame isolee
       d'un en-tete de cas ajouterait un niveau sans rien apprendre. */
    if (dossier.feuilles.length > 1) {
      const entete = document.createElement('li');
      entete.className = 'entete-cas';
      const manquantes = dossier.lames_attendues - dossier.lames;
      entete.innerHTML =
        `<span class="cas-identifiant">${dossier.identifiant}</span>
         <span class="cas-tissu">${dossier.tissu}</span>
         <span class="cas-compte ${dossier.complet ? '' : 'incomplet'}"
               title="${manquantes > 0 ? manquantes + ' lame(s) attendue(s) non numerisee(s)' : 'Cas complet'}"
           >${dossier.lames}/${dossier.lames_attendues}</span>`;
      liste.appendChild(entete);
    }

    dossier.feuilles.forEach((feuille) => {
      const position = index;
      const element = document.createElement('li');
      element.className = dossier.feuilles.length > 1 ? 'feuille-cas' : '';
      element.innerHTML =
        `<img class="vignette" src="/api/vignette/${cheminLame(feuille.nom)}?cote=96" alt="">
         <span class="nom" title="${feuille.nom}">${feuille.libelle}</span>
         <span class="statut ${feuille.statut || 'a_lire'}"
               title="${feuille.statut_libelle || 'A lire'}"></span>`;
      if (feuille.signification) element.title = feuille.signification;
      element.dataset.position = String(position);
      element.onclick = () => ouvrirLame(position);
      liste.appendChild(element);
      index += 1;
    });
  });
}

// ---------------------------------------------------------------- ouverture de lame

/* `BR24-0001/P2_IHC_ER.tif` doit rester un chemin : encoder segment par segment,
   sinon la barre oblique devient %2F et la route ne correspond plus. */
function cheminLame(nom) {
  return String(nom).split('/').map(encodeURIComponent).join('/');
}

async function ouvrirLame(index) {
  if (index < 0 || index >= etat.lames.length) return;
  etat.index = index;
  etat.lame = etat.lames[index].nom;
  etat.ouvertureLame = Date.now();

  [...document.querySelectorAll('#liste-lames li[data-position]')].forEach((el) =>
    el.classList.toggle('active', Number(el.dataset.position) === index));

  etat.infos = await api(`/api/lame/${cheminLame(etat.lame)}`);
  /* Les dimensions en pixels n'interessent personne en clinique. A cette place
     doivent figurer le cas, la lame et son statut. */
  const feuille = etat.lames[index];
  const dossier = etat.cas.find((c) => c.feuilles.includes(feuille));
  const statut = await api(`/api/statut/${cheminLame(etat.lame)}`).catch(() => null);
  // Une lame isolee porte le meme nom comme cas et comme lame : l'ecrire deux fois
  // n'apprend rien.
  const nomCas = dossier ? dossier.identifiant : etat.lame;
  $('fil-ariane').innerHTML =
    `<span class="ariane-cas">${nomCas}</span>`
    + (feuille.libelle === nomCas ? ''
       : `<span class="ariane-lame">${feuille.libelle}</span>`)
    + (statut ? `<span class="ariane-statut ${statut.statut}">${statut.libelle}</span>` : '')
    + `<span class="ariane-taille">${etat.infos.largeur} × ${etat.infos.hauteur} px</span>`;
  $('position-lame').textContent = `${index + 1} / ${etat.lames.length}`;
  $('lame-precedente').disabled = index === 0;
  $('lame-suivante').disabled = index === etat.lames.length - 1;

  $('minimap-image').src = `/api/vignette/${cheminLame(etat.lame)}?cote=400`;

  // Retour a l'etat neuf : l'assistance doit etre reactivee lame par lame.
  etat.analyse = null;
  etat.assistanceActive = false;
  ['bloc-score', 'bloc-confiance', 'bloc-verdict', 'bloc-regions', 'bloc-affichage',
   'bloc-incertitude', 'bloc-gradcam', 'bloc-similaires', 'bloc-decision'].forEach((id) => { $(id).hidden = true; });
  $('similaires-vide').hidden = false;
  $('similaires-contenu').hidden = true;
  $('gradcam-vide').hidden = false;
  $('gradcam-contenu').hidden = true;
  $('bloc-activation').hidden = false;
  $('impression-prealable').value = '';
  $('bouton-activer').disabled = true;
  $('etat-decision').textContent = 'Aucune decision enregistree.';
  $('alertes-qualite').hidden = true;
  ['m-tuiles', 'm-relire', 'm-duree', 'm-coloration']
    .forEach((id) => { $(id).textContent = '—'; });

  chargerEtiquette().then(lireCodeEtiquette);
  chargerAnnotations();

  const alertes = [];
  if (etat.infos.topographie_reelle === false) {
    alertes.push("Dossier de tuiles : la disposition affichee est une commodite, "
      + "elle ne restitue pas la topographie reelle de la lame.");
  }
  if (etat.infos.metadonnees_sensibles?.length) {
    alertes.push(`Metadonnees potentiellement identifiantes dans le fichier : `
      + `${etat.infos.metadonnees_sensibles.join(', ')}.`);
  }
  afficherAlertes(alertes);

  appliquerRotation(0);
  ajusterVue();
  construirePaliers();
  rendre();
}

function afficherAlertes(alertes) {
  const zone = $('alertes-qualite');
  if (!alertes.length) { zone.hidden = true; return; }
  zone.innerHTML = alertes.map((a) => `<div>${a}</div>`).join('');
  zone.hidden = false;
}

// ---------------------------------------------------------------- vue et rendu

function ajusterVue() {
  const rect = toile.getBoundingClientRect();
  const ratio = ratioPixel();
  toile.width = Math.round(rect.width * ratio);
  toile.height = Math.round(rect.height * ratio);
  etat.vue.echelle = Math.min(rect.width / etat.infos.largeur,
                              rect.height / etat.infos.hauteur);
  etat.vue.x = 0; etat.vue.y = 0;
}

function construirePaliers() {
  const conteneur = $('paliers-zoom');
  conteneur.innerHTML = '';
  const bouton = (libelle, action) => {
    const b = document.createElement('button');
    b.textContent = libelle; b.onclick = action;
    conteneur.appendChild(b); return b;
  };
  bouton('Ajuster', () => { ajusterVue(); rendre(); });
  // Les paliers s'adaptent a la lame, comme chez HistomicsUI : une lame moins resolue
  // n'a pas les memes grossissements accessibles. Chaque palier porte sa couleur,
  // reprise dans l'indicateur : le praticien sait ou il en est sans lire le chiffre.
  PALIERS.forEach((facteur) => {
    const cible = facteur * Math.min(toile.width / etat.infos.largeur, 1);
    if (cible > 4) return;
    const b = bouton(`${facteur}×`, () => { zoomVers(cible); });
    b.style.borderLeft = `3px solid ${COULEUR_PALIER[facteur] || '#666'}`;
  });
}

function zoomVers(echelle) {
  const centreX = etat.vue.x + toile.width / (2 * etat.vue.echelle);
  const centreY = etat.vue.y + toile.height / (2 * etat.vue.echelle);
  etat.vue.echelle = Math.max(0.01, Math.min(echelle, 8));
  etat.vue.x = centreX - toile.width / (2 * etat.vue.echelle);
  etat.vue.y = centreY - toile.height / (2 * etat.vue.echelle);
  contraindreVue();
  rendre();
}

function contraindreVue() {
  const largeurVue = toile.width / etat.vue.echelle;
  const hauteurVue = toile.height / etat.vue.echelle;
  etat.vue.x = Math.max(-largeurVue / 2,
    Math.min(etat.vue.x, etat.infos.largeur - largeurVue / 2));
  etat.vue.y = Math.max(-hauteurVue / 2,
    Math.min(etat.vue.y, etat.infos.hauteur - hauteurVue / 2));
}

function rendre() {
  clearTimeout(minuterieRendu);
  dessiner();
  minuterieRendu = setTimeout(chargerRegion, 90);   // on ne bombarde pas le serveur
  majMinimap();
  majEchelle();
}

async function chargerRegion() {
  if (!etat.infos) return;

  /* La requete porte des entiers, la vue des reels. On MEMORISE la geometrie
     effectivement demandee et on dessine l'image a cette place-la, au lieu de
     l'etirer sur toute la toile en supposant qu'elle coincide. C'est cet ecart —
     jusqu'a un demi-pixel de lame, soit quatre pixels ecran au grossissement 8 —
     qui decalait les carres de la carte de chaleur au zoom. */
  const x = Math.floor(etat.vue.x);
  const y = Math.floor(etat.vue.y);
  const largeur = Math.ceil(toile.width / etat.vue.echelle) + 1;
  const hauteur = Math.ceil(toile.height / etat.vue.echelle) + 1;

  /* Jamais plus de pixels que la region n'en contient : demander au serveur
     d'agrandir une region de 135 pixels en 1600 ne cree aucune information, cela
     ne fait qu'interpoler avant l'affichage. Au-dela du 1:1, on laisse le canevas
     agrandir, ce qu'il fait mieux et sans aller-retour reseau. */
  const sortie = Math.min(Math.ceil(toile.width), largeur, 2048);

  const url = `/api/region/${cheminLame(etat.lame)}`
    + `?x=${x}&y=${y}&largeur=${largeur}&hauteur=${hauteur}&sortie=${sortie}`;

  const image = new Image();
  image.onload = () => {
    image.lameX = x; image.lameY = y;
    image.lameLargeur = largeur; image.lameHauteur = hauteur;
    imageCourante = image;
    dessiner();
  };
  image.src = url;
}

function dessiner() {
  contexte.setTransform(1, 0, 0, 1, 0, 0);
  contexte.fillStyle = '#12151a';
  contexte.fillRect(0, 0, toile.width, toile.height);

  // La rotation est une transformation de RENDU. Tout ce qui est dessine ensuite
  // (image, couches, regions) suit le meme repere, donc reste aligne sur le tissu.
  if (etat.rotation) {
    contexte.translate(toile.width / 2, toile.height / 2);
    contexte.rotate(etat.rotation * Math.PI / 180);
    contexte.translate(-toile.width / 2, -toile.height / 2);
  }

  if (imageCourante) {
    /* Le lissage reste actif au-dela du 1:1. Couper net donnait des carres durs
       qui suggerent un damier absent du tissu — ce n'est pas plus honnete qu'un
       flou leger, c'est seulement plus trompeur dans l'autre sens. C'est la mention
       portee par la barre d'echelle qui dit la verite sur le grossissement, pas
       l'aspect de l'image. */
    contexte.imageSmoothingEnabled = true;
    contexte.imageSmoothingQuality = 'high';
    const image = imageCourante;
    contexte.drawImage(
      image,
      (image.lameX - etat.vue.x) * etat.vue.echelle,
      (image.lameY - etat.vue.y) * etat.vue.echelle,
      image.lameLargeur * etat.vue.echelle,
      image.lameHauteur * etat.vue.echelle);
  }
  if (etat.assistanceActive && etat.couchesVisibles && etat.mode !== 'aucun') {
    dessinerCouches();
  }
  dessinerGrille();
  dessinerMesure();
  dessinerAnnotations();
}

/* Attenue tout SAUF les regions retenues, au lieu de poser une teinte par-dessus.
   Consequence : la zone que le pathologiste doit juger garde son aspect H&E exact,
   et aucune couleur artificielle ne se superpose au tissu diagnostique. C'est le
   choix de Paige, et il est meilleur que la carte de chaleur : on voit le tissu la
   ou il compte, on ne le voit plus la ou il ne compte pas. */
function attenuerHorsRegions(tuilesRetenues) {
  if (!imageCourante || !tuilesRetenues.length) return;

  contexte.save();
  // Voile pale sur toute la vue.
  /* 0,72 effacait le tissu hors regions au point qu'on ne pouvait plus le lire.
     Le but est de designer, pas d'aveugler : le pathologiste doit garder la
     possibilite de contredire le modele sur ce qu'il n'a pas retenu. */
  contexte.fillStyle = 'rgba(250, 246, 250, 0.45)';
  contexte.fillRect(0, 0, toile.width, toile.height);

  // Puis on redessine l'image d'origine dans les seules regions retenues.
  contexte.beginPath();
  tuilesRetenues.forEach((tuile) => {
    const x = (tuile.x - etat.vue.x) * etat.vue.echelle;
    const y = (tuile.y - etat.vue.y) * etat.vue.echelle;
    const cote = tuile.cote * etat.vue.echelle;
    contexte.rect(x, y, cote, cote);
  });
  contexte.clip();
  contexte.drawImage(imageCourante, 0, 0, toile.width, toile.height);
  contexte.restore();
}

function dessinerCouches() {
  const tuiles = etat.analyse?.tuiles || [];
  const suspect = $('couche-suspect').checked;
  const incertain = $('couche-incertain').checked;

  if (etat.attenuation) {
    attenuerHorsRegions(tuiles.filter((t) => t.p >= 0.5 && suspect));
  }

  tuiles.forEach((tuile) => {
    const positif = tuile.p >= 0.5;
    if (positif && !suspect) return;
    if (!positif && !(incertain && tuile.relire)) return;
    if (!positif && !tuile.relire) return;

    const x = (tuile.x - etat.vue.x) * etat.vue.echelle;
    const y = (tuile.y - etat.vue.y) * etat.vue.echelle;
    const cote = tuile.cote * etat.vue.echelle;
    if (x + cote < 0 || y + cote < 0 || x > toile.width || y > toile.height) return;

    const couleur = tuile.relire && !positif
      ? [224, 160, 32]                        // a relire
      : degradeChaleur(tuile.p);              // probabilite

    if (etat.mode === 'heatmap' && !etat.attenuation) {
      // Opacite multiplicative : couche x classe. Modele Cytomine, ou une annotation
      // est peinte a 50 % par defaut pour laisser voir le tissu au travers.
      contexte.fillStyle =
        `rgba(${couleur[0]},${couleur[1]},${couleur[2]},${etat.opacite * 0.85})`;
      contexte.fillRect(x, y, cote, cote);
    }
    // Le contour reste opaque quelle que soit l'opacite du remplissage : le tissu
    // transparait, la frontiere reste nette.
    contexte.strokeStyle = `rgb(${couleur[0]},${couleur[1]},${couleur[2]})`;
    contexte.lineWidth = 2;
    contexte.strokeRect(x, y, cote, cote);
  });
}

function degradeChaleur(p) {
  // Bleu -> creme -> rouge. Rouge = vraisemblance elevee, regularite verifiee sur
  // QuPath (Tumor 200,0,0) et Ibex (extremite chaude).
  const bornes = [[44, 90, 160], [240, 240, 192], [200, 58, 58]];
  const t = Math.max(0, Math.min(1, p));
  const [a, b] = t < 0.5 ? [bornes[0], bornes[1]] : [bornes[1], bornes[2]];
  const u = t < 0.5 ? t * 2 : (t - 0.5) * 2;
  return a.map((v, i) => Math.round(v + (b[i] - v) * u));
}

function majMinimap() {
  const image = $('minimap-image');
  if (!image.complete || !image.naturalWidth || !etat.infos) return;
  const cadre = $('minimap-cadre');
  const rx = image.clientWidth / etat.infos.largeur;
  const ry = image.clientHeight / etat.infos.hauteur;
  cadre.style.left = `${etat.vue.x * rx}px`;
  cadre.style.top = `${etat.vue.y * ry}px`;
  cadre.style.width = `${(toile.width / etat.vue.echelle) * rx}px`;
  cadre.style.height = `${(toile.height / etat.vue.echelle) * ry}px`;
}

function majEchelle() {
  const mpp = etat.infos?.microns_par_pixel;
  const element = $('echelle');
  const texte = $('echelle-texte');

  if (!mpp) {
    element.classList.remove('numerique');
    element.classList.add('inconnue');
    texte.textContent = 'echelle inconnue';
    texte.title = "Le fichier ne porte pas de resolution physique : "
      + "aucune mesure en micrometres n'est possible, donc aucune categorie de "
      + "stadification ne peut etre etablie.";
    return;
  }
  element.classList.remove('inconnue');
  const micronsParPixelEcran = mpp / etat.vue.echelle;
  const microns = 76 * micronsParPixelEcran;
  const mesure = microns >= 1000
    ? `${nombre(microns / 1000, 2)} mm` : `${Math.round(microns)} µm`;

  /* Au-dela du 1:1 il n'y a plus de donnee : chaque pixel numerise est etale sur
     plusieurs pixels d'ecran. La barre passait deja en rouge, convention Cytomine,
     mais une couleur seule se remarque mal. On nomme le depassement et son facteur :
     le praticien doit savoir qu'il regarde de l'agrandissement, pas du tissu. */
  const audela = etat.vue.echelle > 1;
  texte.textContent = audela
    ? `${mesure}  ·  ×${nombre(etat.vue.echelle, 1)} au-dela du natif` : mesure;
  texte.title = audela
    ? "Grossissement superieur a la resolution de numerisation. Aucun detail "
      + "supplementaire n'existe dans le fichier : les blocs visibles sont des "
      + "pixels du scanner, pas une structure du tissu."
    : '';
  element.classList.toggle('numerique', audela);
}

// ---------------------------------------------------------------- assistance

$('impression-prealable').onchange = (evenement) => {
  $('bouton-activer').disabled = !evenement.target.value;
};

/* Une analyse porte sur plusieurs centaines de tuiles, avec augmentation au test et
   passes de Monte Carlo : elle dure des minutes. Un bouton fige sur « Analyse en
   cours » est indiscernable d'un blocage, et l'operateur relance. On interroge donc
   l'avancement pendant que la requete est en vol. */
function suivreProgression(bouton) {
  const minuterie = setInterval(async () => {
    try {
      const etape = await api('/api/progression');
      if (!etape.active) return;
      const reste = etape.restant_s !== null && etape.restant_s !== undefined
        ? ` — ${Math.ceil(etape.restant_s / 60)} min restantes` : '';
      bouton.textContent = etape.total
        ? `${etape.libelle} ${etape.courant}/${etape.total}${reste}`
        : `${etape.libelle}…`;
    } catch (erreur) {
      // Le serveur peut etre occupe : on garde le dernier libelle affiche plutot
      // que d'inquieter avec une erreur qui n'en est pas une.
    }
  }, 1000);
  return () => clearInterval(minuterie);
}

$('bouton-activer').onclick = async () => {
  const bouton = $('bouton-activer');
  bouton.disabled = true;
  bouton.textContent = 'Analyse en cours…';
  const arreter = suivreProgression(bouton);
  try {
    etat.analyse = await api('/api/analyser', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ lame: etat.lame }),
    });
    activerAssistance();
  } catch (erreur) {
    afficherAlertes([`Analyse impossible : ${erreur.message}`]);
    bouton.disabled = false;
  } finally {
    arreter();
    bouton.textContent = "Activer l'assistance";
  }
};

function activerAssistance() {
  etat.assistanceActive = true;
  $('onglets').hidden = false;
  montrerOnglet('resultat');
  chargerVerdict();
  peuplerConfiance();
  $('bloc-activation').hidden = true;
  ['bloc-score', 'bloc-confiance', 'bloc-verdict', 'bloc-regions', 'bloc-affichage',
   'bloc-incertitude', 'bloc-gradcam', 'bloc-similaires', 'bloc-decision'].forEach((id) => { $(id).hidden = false; });

  const analyse = etat.analyse;
  const maximum = analyse.tuiles.reduce((m, t) => Math.max(m, t.p), 0);
  $('score-valeur').textContent = nombre(maximum, 4);
  peuplerConclusion(analyse.conclusion);

  $('m-tuiles').textContent = analyse.inference.tuiles;
  $('m-relire').textContent =
    `${analyse.inference.a_relire} (${Math.round(100 * analyse.inference.a_relire / analyse.inference.tuiles)} %)`;
  $('m-duree').textContent = `${analyse.inference.ms_par_tuile} ms`;
  $('m-coloration').textContent = analyse.coloration
    ? `Macenko, H:E ${nombre(analyse.coloration.ratio_he, 3)}` : 'non appliquee';

  const alertes = [...(analyse.tuilage.alertes || [])];
  if (etat.infos.topographie_reelle === false) {
    alertes.push("Dossier de tuiles : la disposition affichee ne restitue pas la "
      + "topographie reelle de la lame.");
  }
  afficherAlertes(alertes);

  peuplerRegions(analyse.regions);
  peuplerIncertitude(analyse);
  rendre();
}

function peuplerRegions(regions) {
  const liste = $('liste-regions');
  liste.innerHTML = '';
  if (!regions.length) {
    // Un etat vide dit ce qu'il signifie, pas seulement qu'il est vide. Ici, l'absence
    // de region est un resultat clinique, pas un echec de l'outil.
    liste.innerHTML =
      `<li class="vide">
         <span class="symbole">○</span>
         <span class="titre">Aucune region au-dessus du seuil</span>
         <span class="detail">Aucune tuile n'atteint 0,50. La lame reste a valider :
           l'absence de signal n'est pas un diagnostic.</span>
       </li>`;
    return;
  }
  regions.forEach((region, rang) => {
    /* Sans echelle physique, la taille en millimetres n'existe pas. On donne le
       nombre de tuiles, accorde, plutot que de repeter « echelle inconnue » a
       chaque ligne : l'information est deja portee une fois par la conclusion. */
    const taille = region.taille_mm !== null
      ? `${nombre(region.taille_mm, 2)} mm`
      : `${region.tuiles} tuile${region.tuiles > 1 ? 's' : ''}`;
    const element = document.createElement('li');
    element.innerHTML =
      `<span class="rang">${rang + 1}</span>
       <span class="details">
         <span class="taille">${taille}</span>
         <span class="categorie">${
           region.taille_mm !== null ? region.categorie : 'taille non mesurable'}</span>
       </span>
       ${region.a_relire ? '<span class="drapeau" title="Contient une tuile signalee">⚠</span>' : ''}`;
    element.title = region.note
      || `p max ${nombre(region.probabilite_max, 4)}, ${region.tuiles} tuiles`;
    element.onclick = () => allerVers(region);
    liste.appendChild(element);
  });
}

function allerVers(region) {
  etat.vue.echelle = Math.min(
    toile.width / (region.largeur * 3), toile.height / (region.hauteur * 3), 4);
  etat.vue.x = region.x + region.largeur / 2 - toile.width / (2 * etat.vue.echelle);
  etat.vue.y = region.y + region.hauteur / 2 - toile.height / (2 * etat.vue.echelle);
  contraindreVue();
  rendre();
}

function peuplerIncertitude(analyse) {
  const tuiles = analyse.tuiles || [];
  const mesurees = tuiles.filter((t) => t.mesuree);
  const signalees = tuiles.filter((t) => t.relire);

  $('i-mesurees').textContent = `${mesurees.length} / ${tuiles.length}`;
  $('i-signalees').textContent = tuiles.length
    ? `${signalees.length} (${Math.round(100 * signalees.length / tuiles.length)} %)` : '—';

  /* Mediane et non moyenne : la distribution des ecarts-types est asymetrique, et une
     moyenne serait tiree par la poignee de tuiles les plus incertaines. */
  if (mesurees.length) {
    const tries = mesurees.map((t) => t.sigma).sort((a, b) => a - b);
    $('i-median').textContent = nombre(tries[Math.floor(tries.length / 2)], 4);
  } else {
    $('i-median').textContent = 'aucune';
  }

  const part = tuiles.length ? signalees.length / tuiles.length : 0;
  $('tri-part').style.width = `${Math.round(part * 100)} %`;

  /* On dit ce que le chiffre implique pour le praticien, pas seulement sa valeur.
     Et l'on nomme le cas ou le tri deborde : sur des donnees hors domaine, le seuil
     calibre sur le test verrouille se declenche partout — c'est une alarme utile,
     pas une panne, mais il faut le dire. */
  const horsDomaine = part > 0.3;
  $('tri-lecture').innerHTML = horsDomaine
    ? `<strong>${Math.round(part * 100)} %</strong> des tuiles sont signalees, bien `
      + `au-dela des 10 % attendus. Le seuil est calibre sur PatchCamelyon : un tel `
      + `debordement indique que cette lame s'ecarte du domaine d'entrainement. `
      + `A interpreter comme une alerte de decalage, pas comme un tri exploitable.`
    : `Relire <strong>${signalees.length}</strong> tuile(s) sur ${tuiles.length} `
      + `couvre les cas ou le modele hesite le plus. Les tuiles hors de la bande `
      + `[0,05 ; 0,95] ne sont pas mesurees : leur confiance rend l'incertitude `
      + `negligeable.`;
}

/* On retient la tuile la plus proche plutot que celle qui contient exactement le clic :
   avec un pas de 192 pour un cote de 96, la moitie de la surface n'appartient a aucune
   tuile analysee, et un clic y resterait sans effet, ce qui se lit comme une panne
   plutot que comme une absence de donnee. */
function tuilePlusProche(xLame, yLame) {
  const tuiles = etat.analyse?.tuiles || [];
  let tuile = null;
  let meilleure = Infinity;
  for (const candidate of tuiles) {
    const dx = xLame - (candidate.x + candidate.cote / 2);
    const dy = yLame - (candidate.y + candidate.cote / 2);
    const distance = dx * dx + dy * dy;
    if (distance < meilleure) { meilleure = distance; tuile = candidate; }
  }
  // Au-dela de trois cotes de tuile, le clic vise manifestement autre chose.
  return tuile && Math.sqrt(meilleure) <= tuile.cote * 3 ? tuile : null;
}

/* Ce qui s'affiche en tete n'est pas une probabilite mais une TAILLE et une CATEGORIE.
   Les seuils de 0,2 mm et 2 mm decident du stade pN et de la conduite a tenir ; un
   score de 0,95 ne dit rien a un pathologiste. Convention relevee chez Paige, qui
   n'affiche aucune probabilite nulle part dans son panneau d'analyse. */
function peuplerConclusion(conclusion) {
  if (!conclusion) return;
  const titre = $('conclusion-titre');
  const categorie = $('conclusion-categorie');
  const implication = $('conclusion-implication');

  titre.textContent = conclusion.titre;
  titre.className = conclusion.etat === 'mesuree' ? 'mesure' : 'indetermine';
  $('conclusion-detail').textContent = conclusion.detail;

  if (conclusion.categorie) {
    categorie.textContent = conclusion.categorie;
    // Une categorie sans consequence therapeutique ne doit pas alarmer comme une
    // macrometastase. La couleur suit la consequence, pas le score.
    categorie.className = 'categorie ' + (
      conclusion.categorie === 'macrometastase' ? 'grave'
        : conclusion.categorie === 'micrometastase' ? 'intermediaire' : 'sans-suite');
    categorie.hidden = false;
  } else {
    categorie.hidden = true;
  }

  if (conclusion.implication) {
    implication.textContent = conclusion.implication;
    implication.hidden = false;
  } else {
    implication.hidden = true;
  }
}

// ---------------------------------------------------------------- explicabilite

/* Le Grad-CAM est demande a la tuile, pas calcule pour toute la lame : une passe
   arriere par tuile couterait cher pour une information que le praticien ne consulte
   que sur les quelques regions qui l'interrogent. */
async function expliquerTuile(xLame, yLame) {
  const tuile = tuilePlusProche(xLame, yLame);
  if (!tuile) return;

  $('gradcam-vide').hidden = true;
  $('gradcam-contenu').hidden = false;
  const requete = `${cheminLame(etat.lame)}?x=${tuile.x}&y=${tuile.y}&cote=${tuile.cote}`;
  $('gradcam-image').src = `/api/gradcam/${requete}`;

  try {
    const mesures = await api(`/api/expliquer/${requete}`);
    const reperes = mesures.reperes;

    $('g-ratio').textContent = nombre(mesures.ratio_centre, 2);
    $('g-proba').textContent = nombre(mesures.probabilite, 4);
    $('g-chute').textContent = nombre(mesures.chute, 3);

    // Une valeur brute ne dit rien : on la situe par rapport a ce qui a ete mesure sur
    // le test verrouille, sinon le praticien ne sait pas si 1,4 est bon ou mauvais.
    const surCentre = mesures.ratio_centre >= 1.0;
    const positive = mesures.probabilite >= 0.5;

    /* Le test contrefactuel n'a de sens que sur une prediction positive : il verifie
       que le modele DEPEND de ce qu'il dit regarder. Sur une tuile negative, masquer
       l'attention peut faire remonter la probabilite, et interpreter cette valeur
       comme une mesure de dependance serait un contresens. */
    const lectureChute = positive
      ? `Masquer les 20 % de pixels les plus regardes fait varier la probabilite de `
        + `${nombre(mesures.chute, 3)}, ${mesures.chute >= reperes.chute_mediane
            ? 'au-dessus' : 'en dessous'} de la mediane de `
        + `${nombre(reperes.chute_mediane, 3)} mesuree sur 250 patches positifs.`
      : `Le test contrefactuel ne s'interprete que sur une prediction positive : `
        + `ici la probabilite est de ${nombre(mesures.probabilite, 3)}.`;

    $('gradcam-lecture').innerHTML =
      `L'attention porte ${surCentre ? '<strong>sur</strong>' : '<strong>hors</strong>'} `
      + `de la region diagnostique centrale (reperes mesures : `
      + `${nombre(reperes.ratio_centre_cancer, 2)} sur les cancers, `
      + `${nombre(reperes.ratio_centre_sain, 2)} sur les sains). `
      + lectureChute
      + ` Cette carte n'est pas un contour de lesion.`;
  } catch (erreur) {
    $('gradcam-lecture').textContent = `Mesures indisponibles : ${erreur.message}`;
  }
}

async function chercherSimilaires(xLame, yLame) {
  const tuile = tuilePlusProche(xLame, yLame);
  if (!tuile) return;

  $('similaires-vide').hidden = true;
  $('similaires-contenu').hidden = false;
  const liste = $('liste-similaires');
  liste.innerHTML = '<li class="note">Recherche...</li>';

  try {
    const url = `/api/similaires/${cheminLame(etat.lame)}`
      + `?x=${tuile.x}&y=${tuile.y}&cote=${tuile.cote}`;
    const donnees = await api(url);
    const resume = donnees.resume;

    liste.innerHTML = '';
    donnees.voisins.forEach((voisin) => {
      const element = document.createElement('li');
      const vignette = `/api/region/${cheminLame(etat.lame)}`
        + `?x=${voisin.x}&y=${voisin.y}&largeur=${voisin.cote}`
        + `&hauteur=${voisin.cote}&sortie=64`;
      element.innerHTML =
        `<img src="${vignette}" alt="">
         <span class="infos">
           <span class="sim">${nombre(voisin.similarite, 3)}</span>
           <span class="etiq">${voisin.etiquette} - p ${nombre(voisin.probabilite, 3)}</span>
         </span>
         <span class="provenance ${voisin.provenance}">${
           voisin.provenance === 'verdict' ? 'verdict' : 'prediction'}</span>`;
      element.title = `Tuile (${voisin.x}, ${voisin.y})`;
      element.onclick = () => allerVers({ x: voisin.x, y: voisin.y,
                                          largeur: voisin.cote, hauteur: voisin.cote });
      liste.appendChild(element);
    });

    /* La concordance ne dit pas que la prediction est juste : elle dit si le modele
       traite ce cas comme il traite ses semblables. Un cas isole merite un regard
       meme quand le score est confiant, et c'est la l'interet de cette methode. */
    const isole = resume.concordance !== null && resume.concordance < 0.6;
    $('similaires-lecture').innerHTML = resume.voisins
      ? `${resume.voisins} voisins, dont <strong>${Math.round(resume.concordance * 100)} %</strong> `
        + `en « ${resume.etiquette_majoritaire} ». `
        + (isole ? `<strong>Cas isole</strong> : le modele ne le rapproche pas nettement `
                 + `d'un groupe. A regarder meme si le score est confiant. `
                 : `Le modele traite ce cas comme ses semblables. `)
        + `Ces etiquettes sont des predictions du modele, pas des verdicts valides. `
        + `Repere mesure sur le test verrouille : precision au rang 5 de 97,9 %.`
      : 'Aucun voisin dans la base de cette lame.';
  } catch (erreur) {
    liste.innerHTML = '';
    $('similaires-lecture').textContent = `Recherche indisponible : ${erreur.message}`;
  }
}

// ---------------------------------------------------------------- decision

document.querySelectorAll('.issue').forEach((bouton) => {
  bouton.onclick = async () => {
    if (!etat.analyse) return;
    const duree = etat.ouvertureLame ? (Date.now() - etat.ouvertureLame) / 1000 : null;
    try {
      const reponse = await api('/api/decision', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          lame: etat.lame,
          issue: bouton.dataset.issue,
          commentaire: $('commentaire').value,
          assistance_active: etat.assistanceActive,
          duree_lecture_s: duree,
        }),
      });
      document.querySelectorAll('.issue').forEach((b) => b.classList.remove('retenue'));
      bouton.classList.add('retenue');
      $('etat-decision').textContent =
        `Decision #${reponse.decision_id} : ${reponse.issue}, enregistree au journal.`;
      etat.lames[etat.index].analysee = true;
      peuplerListeLames();
      [...$('liste-lames').children][etat.index]?.classList.add('active');
    } catch (erreur) {
      $('etat-decision').textContent = `Echec de l'enregistrement : ${erreur.message}`;
    }
  };
});

$('bouton-audit').onclick = async () => {
  if (!etat.analyse) return;
  const piste = await api(`/api/audit/${etat.analyse.analyse_id}`);
  $('contenu-audit').textContent = JSON.stringify(piste, null, 2);
  $('fenetre-audit').showModal();
};

$('bouton-aide').onclick = () => $('fenetre-aide').showModal();

// ---------------------------------------------------------------- affichage

document.querySelectorAll('input[name="mode"]').forEach((radio) => {
  radio.onchange = () => { etat.mode = radio.value; dessiner(); };
});
['couche-suspect', 'couche-incertain'].forEach((id) => { $(id).onchange = dessiner; });
$('mode-attenuation').onchange = (evenement) => {
  etat.attenuation = evenement.target.checked;
  dessiner();
};
$('opacite-couches').oninput = (evenement) => {
  etat.opacite = parseFloat(evenement.target.value);
  $('valeur-opacite').textContent = nombre(etat.opacite, 2);
  dessiner();
};

// ---------------------------------------------------------------- rotation

/* Le pathologiste oriente sa lame au microscope sans y penser. Le tissu n'arrive pas
   toujours dans le bon sens sous le scanner, et une orientation contrariee ralentit la
   lecture d'une lame qu'il faut boucler en une a deux minutes.

   La rotation porte sur l'AFFICHAGE seul : les coordonnees de tuiles, les regions et le
   journal restent dans le repere de la lame. Faire tourner les donnees invaliderait
   toute la tracabilite. */
/* Convertit une position ecran en coordonnees de lame, en defaisant la rotation.
   Sans cela, un clic sur une lame tournee designerait une tuile decalee — et
   l'explication porterait sur le mauvais tissu. */
function ecranVersLame(px, py) {
  let x = px;
  let y = py;
  if (etat.rotation) {
    const rad = -etat.rotation * Math.PI / 180;
    const cx = toile.width / 2;
    const cy = toile.height / 2;
    const dx = px - cx;
    const dy = py - cy;
    x = cx + dx * Math.cos(rad) - dy * Math.sin(rad);
    y = cy + dx * Math.sin(rad) + dy * Math.cos(rad);
  }
  return [etat.vue.x + x / etat.vue.echelle, etat.vue.y + y / etat.vue.echelle];
}

function appliquerRotation(angle) {
  etat.rotation = ((angle % 360) + 360) % 360;
  $('cadran-valeur').textContent = `${Math.round(etat.rotation)}°`;
  $('cadran-aiguille').setAttribute(
    'transform', `rotate(${etat.rotation} 50 50)`);
  dessiner();
}

function installerCadran() {
  const cadran = $('cadran');
  let actif = false;

  const angleDepuis = (evenement) => {
    const rect = cadran.getBoundingClientRect();
    const dx = evenement.clientX - (rect.left + rect.width / 2);
    const dy = evenement.clientY - (rect.top + rect.height / 2);
    // atan2 mesure depuis l'axe des x ; on decale de 90 degres pour que zero soit
    // en haut, comme sur un cadran de montre.
    return Math.atan2(dy, dx) * 180 / Math.PI + 90;
  };

  cadran.addEventListener('pointerdown', (evenement) => {
    actif = true;
    cadran.classList.add('tourne');
    cadran.setPointerCapture(evenement.pointerId);
    appliquerRotation(angleDepuis(evenement));
  });
  cadran.addEventListener('pointermove', (evenement) => {
    if (actif) appliquerRotation(angleDepuis(evenement));
  });
  cadran.addEventListener('pointerup', (evenement) => {
    actif = false;
    cadran.classList.remove('tourne');
    cadran.releasePointerCapture(evenement.pointerId);
  });
  // Un clic simple sur le cadran, sans glisser, remet a zero : c'est le geste que
  // l'on cherche quand on s'est perdu dans l'orientation.
  cadran.addEventListener('dblclick', () => appliquerRotation(0));
}

// ---------------------------------------------------------------- limites et verdict

/* Les limites sont servies par l'API, jamais ecrites en dur ici : une limite qui vit
   dans le code de rendu finit par diverger du modele qu'elle est censee decrire.
   Elles sont affichees AVANT toute analyse — une limite lue apres coup n'a rien servi. */
async function chargerLimites() {
  const { limites } = await api('/api/limites');
  $('liste-limites').innerHTML = limites.map((limite) => `
    <li class="limite">
      <button class="limite-titre" type="button">${limite.titre}</button>
      <div class="limite-detail" hidden>
        <p>${limite.detail}</p>
        <p class="source">${limite.source}</p>
      </div>
    </li>`).join('');
  [...document.querySelectorAll('.limite-titre')].forEach((bouton) => {
    bouton.onclick = () => {
      const detail = bouton.nextElementSibling;
      detail.hidden = !detail.hidden;
      bouton.classList.toggle('ouverte', !detail.hidden);
    };
  });
}

/* Verdict a l'echelle de la lame. Volontairement dans son propre bloc : le fondre
   avec le score de regions laisserait croire a une mesure unique, alors que le
   regroupement declare une lame positive des qu'une tuile franchit 0,5, la ou le
   modele a instances multiples apprend a ponderer les tuiles. */
/* Etiquette physique. Chargee a l'ouverture mais jamais imposee : le bloc reste
   masque si le fichier n'en porte pas, ce qui est le cas de tout dossier de tuiles. */
async function chargerEtiquette() {
  const bloc = $('bloc-etiquette');
  const absente = $('etiquette-absente');
  const vider = () => {
    absente.hidden = false;
    $('etiquette-onglets').innerHTML = '';
    $('etiquette-image').hidden = true;
    $('etiquette-code').hidden = true;
    $('bouton-detacher').hidden = true;
    $('etiquette-avertissement').textContent = '';
  };

  let disponibles;
  try {
    disponibles = await api(`/api/associees/${cheminLame(etat.lame)}`);
  } catch (erreur) {
    vider();
    return;
  }
  if (!disponibles.images.length) { vider(); return; }

  absente.hidden = true;
  $('bouton-detacher').hidden = false;
  $('etiquette-avertissement').textContent = disponibles.avertissement || '';
  $('etiquette-onglets').innerHTML = disponibles.images.map((image, rang) =>
    `<button data-cle="${image.cle}" class="${rang === 0 ? 'actif' : ''}"
     >${image.libelle}</button>`).join('');

  const montrer = (cle) => {
    const vue = $('etiquette-image');
    vue.src = `/api/associee/${cheminLame(etat.lame)}?cle=${encodeURIComponent(cle)}`;
    vue.hidden = false;
    etat.etiquetteCle = cle;
  };
  [...$('etiquette-onglets').children].forEach((bouton) => {
    bouton.onclick = () => {
      [...$('etiquette-onglets').children].forEach((b) =>
        b.classList.toggle('actif', b === bouton));
      montrer(bouton.dataset.cle);
    };
  });
  montrer(disponibles.images[0].cle);
}

/* « Pop-out slide label » chez Paige : l'etiquette reste visible pendant qu'on
   navigue dans le tissu. Le pathologiste verifie l'identite sans perdre sa place. */
$('bouton-detacher').onclick = () => {
  const source = `/api/associee/${cheminLame(etat.lame)}`
    + `?cle=${encodeURIComponent(etat.etiquetteCle || 'label')}`;
  const fenetre = window.open('', 'etiquette', 'width=420,height=340');
  if (!fenetre) return;
  fenetre.document.title = `Etiquette — ${etat.lame}`;
  fenetre.document.body.style.cssText =
    'margin:0;background:#12151a;display:grid;place-items:center;height:100vh';
  const image = fenetre.document.createElement('img');
  image.src = source;
  image.style.cssText = 'max-width:100%;max-height:100%';
  fenetre.document.body.appendChild(image);
};

async function chargerVerdict() {
  $('bloc-verdict').hidden = false;
  let verdict;
  try {
    verdict = await api(`/api/verdict/${cheminLame(etat.lame)}`);
  } catch (erreur) {
    verdict = { disponible: false, raison: erreur.message, repli: '' };
  }

  $('verdict-disponible').hidden = !verdict.disponible;
  $('verdict-indisponible').hidden = !!verdict.disponible;

  if (!verdict.disponible) {
    $('verdict-raison').textContent = verdict.raison;
    $('verdict-repli').textContent = verdict.repli || '';
    return;
  }

  const perf = verdict.performances || {};
  $('verdict-probabilite').textContent =
    `${nombre(100 * verdict.probabilite, 1)} % — ${verdict.positive ? 'positive' : 'negative'}`;
  $('verdict-probabilite').className =
    `verdict-valeur ${verdict.positive ? 'positive' : 'negative'}`;
  $('verdict-methode').textContent =
    `${verdict.methode}, sur ${verdict.tuiles} tuiles`
    + (verdict.echantillonne ? ' (sac echantillonne)' : '');
  $('verdict-performance').textContent = perf.auc_validation_croisee
    ? `AUC ${nombre(perf.auc_validation_croisee, 4)} ± ${nombre(perf.ecart_type, 4)}`
      + ` sur ${perf.lames_test} lames de ${perf.jeu}, validation croisee 5 plis.`
    : '';

  /* Un verdict de lame sans les tuiles qui l'ont porte demande au pathologiste de
     croire un nombre. L'attention est la seule justification verifiable. */
  $('verdict-decisives').innerHTML = (verdict.decisives || []).map((entree) => `
    <li><span class="rang">${entree.rang}</span>
        <span class="tuile">tuile ${entree.tuile}</span>
        <span class="poids">${nombre(100 * entree.poids, 2)} %</span></li>`).join('');
}

$('bouton-compte-rendu').onclick = () => {
  if (!etat.analyse) {
    afficherAlertes(['Aucune analyse a exporter pour cette lame.']);
    return;
  }
  // Telechargement direct : le compte rendu est du texte, il n'a pas a transiter
  // par la memoire de la page.
  window.location.href = `/api/compte-rendu/${cheminLame(etat.lame)}`;
};

/* Galerie de confiance. Chaque tuile est rendue par la route de region : aucune
   image supplementaire n'est stockee, et ce qui s'affiche est exactement ce que le
   modele a lu. */
function peuplerConfiance() {
  const tuiles = (etat.analyse && etat.analyse.tuiles) || [];
  if (!tuiles.length) { $('bloc-confiance').hidden = true; return; }

  const groupes = new Map();
  tuiles.forEach((tuile, rang) => {
    const cle = (tuile.confiance || {}).cle || 'inconnu';
    if (!groupes.has(cle)) {
      groupes.set(cle, { libelle: (tuile.confiance || {}).libelle || cle, tuiles: [] });
    }
    groupes.get(cle).tuiles.push(Object.assign({ rang }, tuile));
  });

  /* Ordre decroissant d'affirmation : le pathologiste lit d'abord ce que le modele
     assume, et descend vers ce qu'il n'assume pas. */
  const ordre = ['certain', 'tres_confiant', 'confiant', 'probable',
                 'penche_positif', 'indecis', 'penche_negatif'];

  $('galerie-confiance').innerHTML = ordre
    .filter((cle) => groupes.has(cle))
    .map((cle) => {
      const groupe = groupes.get(cle);
      const vignettes = groupe.tuiles.slice(0, 24).map((tuile) => `
        <img class="vignette-confiance" data-x="${tuile.x}" data-y="${tuile.y}"
             src="/api/region/${cheminLame(etat.lame)}?x=${tuile.x}&y=${tuile.y}`
             + `&largeur=${tuile.cote}&hauteur=${tuile.cote}&sortie=48"
             title="p = ${nombre(tuile.p, 4)}${tuile.mesuree ? ', sigma = ' + nombre(tuile.sigma, 4) : ''}"
             alt="">`).join('');
      const reste = groupe.tuiles.length > 24
        ? `<span class="reste">+${groupe.tuiles.length - 24}</span>` : '';
      return `<div class="groupe-confiance ${cle}">
                <h3>${groupe.libelle}<span class="compte">${groupe.tuiles.length}</span></h3>
                <div class="vignettes">${vignettes}${reste}</div>
              </div>`;
    }).join('');

  [...document.querySelectorAll('.vignette-confiance')].forEach((image) => {
    image.onclick = () => {
      etat.vue.x = Number(image.dataset.x) - toile.width / (2 * etat.vue.echelle);
      etat.vue.y = Number(image.dataset.y) - toile.height / (2 * etat.vue.echelle);
      contraindreVue();
      rendre();
    };
  });
  $('bloc-confiance').hidden = false;
}

/* Lecture du code de l'etiquette. Le but n'est pas cosmetique : c'est de detecter
   qu'on a ouvert la lame d'une autre patiente. La concordance est SIGNALEE, jamais
   tranchee — une alerte souvent fausse finit par etre ignoree. */
async function lireCodeEtiquette() {
  const ligne = $('etiquette-code');
  ligne.hidden = true;
  let lecture;
  try {
    lecture = await api(`/api/qr/${cheminLame(etat.lame)}`);
  } catch (erreur) {
    return;
  }
  if (!lecture.disponible || !lecture.trouve) {
    if (lecture.raison) { ligne.textContent = lecture.raison; ligne.hidden = false; }
    return;
  }
  ligne.textContent = lecture.concorde
    ? `Code lu : ${lecture.contenu} — concorde avec ${lecture.attendu}.`
    : `Code lu : ${lecture.contenu} — NE CONCORDE PAS avec ${lecture.attendu}. A verifier.`;
  ligne.classList.toggle('avertissement', !lecture.concorde);
  ligne.hidden = false;
}

// ---------------------------------------------------------------- vues

/* Deux vues de premier niveau : la liste des cas et la lame ouverte. La liste est
   l'ecran de travail reel d'un pathologiste ; la visionneuse est ce dans quoi il
   entre pour un cas donne. */
function montrerVue(nom) {
  etat.vue2 = nom;
  $('vue-reglages').hidden = nom !== 'reglages';
  if (nom === 'reglages') chargerProfil();
  $('vue-tableau').hidden = nom !== 'tableau';
  $('zone-image').hidden = nom !== 'lame';
  $('colonne-gauche').hidden = nom !== 'lame';
  $('colonne-droite').hidden = nom !== 'lame';
  [...document.querySelectorAll('#vues button')].forEach((b) =>
    b.classList.toggle('actif', b.dataset.vue === nom));
  if (nom === 'tableau') peuplerTableau();
  else $('tiroir-lames').hidden = true;
}

[...document.querySelectorAll('#vues button')].forEach((bouton) => {
  bouton.onclick = () => montrerVue(bouton.dataset.vue);
});

$('retour-accueil').onclick = () => {
  // Retour a l'accueil sans perdre la session : le praticien reste declare.
  $('accueil').hidden = false;
  $('accueil-session').querySelector('button').textContent = 'Reprendre la session';
};

let triCourant = { colonne: 'identifiant', ordre: 1 };
let filtresActifs = new Set();

/* Etat de l'analyse, distinct du statut de travail. Chez Paige c'est une colonne a
   part : que la machine ait tourne et que le medecin ait valide sont deux faits
   independants, et les melanger ferait croire qu'une analyse vaut une validation. */
const MARQUES_IA = {
  a_lire: { signe: '○', titre: "Non analysee" },
  en_cours: { signe: '◐', titre: "Analysee, en attente de validation" },
  signe: { signe: '●', titre: "Analysee et validee" },
};

function peuplerTableau() {
  const filtre = ($('recherche-cas').value || '').toLowerCase();
  const lignes = etat.cas
    .filter((c) => !filtre
      || `${c.identifiant} ${c.tissu} ${c.prelevement} ${c.colorations.join(' ')}`
        .toLowerCase().includes(filtre))
    .map((c) => {
      /* Le statut d'un cas est celui de sa lame la moins avancee : un cas n'est
         valide que lorsque toutes ses lames le sont. */
      const statuts = c.feuilles.map((f) => f.statut || 'a_lire');
      const statut = statuts.includes('a_lire') ? 'a_lire'
        : statuts.includes('en_cours') ? 'en_cours' : 'signe';
      return Object.assign({}, c, { statut });
    });

  const retenues = lignes.filter((c) => !filtresActifs.size
    || [...filtresActifs].some((f) => f === 'incomplet' ? !c.complet : c.statut === f));
  $('filtres-compte').textContent = filtresActifs.size
    ? `${retenues.length} sur ${etat.cas.length}` : `${etat.cas.length} cas`;
  $('recherche-cas').placeholder = `Rechercher parmi ${etat.cas.length} cas`;
  lignes.length = 0;
  lignes.push(...retenues);

  const ordre = { a_lire: 0, en_cours: 1, signe: 2 };
  lignes.sort((a, b) => {
    const col = triCourant.colonne;
    const va = col === 'statut' ? ordre[a.statut]
      : col === 'lames' ? a.lames
      : col === 'colorations' ? a.colorations.join(' ') : a[col];
    const vb = col === 'statut' ? ordre[b.statut]
      : col === 'lames' ? b.lames
      : col === 'colorations' ? b.colorations.join(' ') : b[col];
    return (va > vb ? 1 : va < vb ? -1 : 0) * triCourant.ordre;
  });

  const LIBELLES_STATUT = { a_lire: 'A lire', en_cours: 'En cours', signe: 'Validee' };
  const corps = $('tableau-cas').querySelector('tbody');
  corps.innerHTML = lignes.map((c) => `
    <tr data-cas="${c.identifiant}">
      <td class="colonne-ia ${c.statut}" title="${MARQUES_IA[c.statut].titre}"
        >${MARQUES_IA[c.statut].signe}</td>
      <td class="cellule-cas">${c.identifiant}</td>
      <td>${c.tissu}</td>
      <td>${c.prelevement}</td>
      <td class="cellule-colorations">${c.colorations.join(' · ')}</td>
      <td class="cellule-lames ${c.complet ? '' : 'incomplet'}"
          title="${c.complet ? 'Cas complet' : 'Lames attendues non numerisees'}"
        >${c.lames}/${c.lames_attendues}</td>
      <td><span class="etiquette-statut ${c.statut}">${LIBELLES_STATUT[c.statut]}</span></td>
    </tr>`).join('');
  $('tableau-vide').hidden = lignes.length > 0;

  [...corps.querySelectorAll('tr')].forEach((ligne) => {
    ligne.onclick = () => {
      [...corps.querySelectorAll('tr')].forEach((l) =>
        l.classList.toggle('active', l === ligne));
      ouvrirTiroir(ligne.dataset.cas);
    };
  });
}

/* Tiroir a lames. Le geste de FullFolio : on selectionne un cas dans la liste, le
   panneau de droite montre ses lames groupees par prelevement, avec l'etiquette et
   la vue macro de chacune, puis on entre. */
function ouvrirTiroir(identifiant) {
  const dossier = etat.cas.find((c) => c.identifiant === identifiant);
  if (!dossier) return;
  etat.casSelectionne = dossier;

  const groupes = new Map();
  dossier.feuilles.forEach((feuille) => {
    // « P2 · HER2 » : le prelevement est le prefixe avant le point median.
    const partie = feuille.libelle.includes(' · ')
      ? feuille.libelle.split(' · ')[0] : '1';
    if (!groupes.has(partie)) groupes.set(partie, []);
    groupes.get(partie).push(feuille);
  });

  $('tiroir-cas').textContent = dossier.identifiant;
  $('tiroir-compte').textContent =
    `Prelevements : ${groupes.size}   ·   Lames : ${dossier.lames}`;

  $('tiroir-contenu').innerHTML = [...groupes.entries()].map(([partie, feuilles]) => `
    <section class="tiroir-groupe">
      <h3>${partie}<span>${feuilles.length}</span></h3>
      ${feuilles.map((feuille) => `
        <div class="tiroir-lame" data-nom="${feuille.nom}">
          <span class="tiroir-libelle">${feuille.libelle}
            <em class="${feuille.statut || 'a_lire'}"></em></span>
          <img class="tiroir-etiquette" alt=""
               src="/api/associee/${cheminLame(feuille.nom)}?cle=label"
               onerror="this.classList.add('absente'); this.src='data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7'">
          <img class="tiroir-macro" alt=""
               src="/api/vignette/${cheminLame(feuille.nom)}?cote=160">
        </div>`).join('')}
    </section>`).join('');

  [...document.querySelectorAll('.tiroir-lame')].forEach((element) => {
    element.onclick = () => {
      [...document.querySelectorAll('.tiroir-lame')].forEach((l) =>
        l.classList.toggle('active', l === element));
      etat.lameChoisie = element.dataset.nom;
    };
  });
  etat.lameChoisie = dossier.feuilles[0].nom;
  const premiere = document.querySelector('.tiroir-lame');
  if (premiere) premiere.classList.add('active');
  $('tiroir-lames').hidden = false;
}

$('tiroir-fermer').onclick = () => { $('tiroir-lames').hidden = true; };
$('tiroir-ouvrir').onclick = () => {
  const cible = etat.lames.findIndex((f) => f.nom === etat.lameChoisie);
  if (cible >= 0) { montrerVue('lame'); ouvrirLame(cible); }
};

[...document.querySelectorAll('#filtres-cas .filtre')].forEach((bouton) => {
  bouton.onclick = () => {
    const cle = bouton.dataset.filtre;
    if (filtresActifs.has(cle)) filtresActifs.delete(cle);
    else filtresActifs.add(cle);
    bouton.classList.toggle('actif', filtresActifs.has(cle));
    peuplerTableau();
  };
});

$('recherche-cas').oninput = peuplerTableau;
[...document.querySelectorAll('#tableau-cas th[data-tri]')].forEach((entete) => {
  entete.onclick = () => {
    triCourant = triCourant.colonne === entete.dataset.tri
      ? { colonne: entete.dataset.tri, ordre: -triCourant.ordre }
      : { colonne: entete.dataset.tri, ordre: 1 };
    [...document.querySelectorAll('#tableau-cas th')].forEach((e) =>
      e.classList.remove('tri-asc', 'tri-desc'));
    entete.classList.add(triCourant.ordre > 0 ? 'tri-asc' : 'tri-desc');
    peuplerTableau();
  };
});

// ---------------------------------------------------------------- reglages

async function chargerProfil() {
  const profil = await api('/api/profil');
  $('reglages-empreinte').textContent = `Empreinte du profil : ${profil.empreinte}`
    + (profil.modifie_le ? ` · modifie le ${profil.modifie_le.slice(0, 10)}`
       + (profil.modifie_par ? ` par ${profil.modifie_par}` : '') : '');
  ['laboratoire', 'site', 'scanner', 'coloration'].forEach((cle) => {
    $(`p-${cle}`).value = profil[cle] || '';
  });

  $('champs-calibrables').innerHTML = Object.entries(profil.calibrable_specifications)
    .map(([cle, spec]) => {
      const fixe = spec.min === spec.max;
      return `<label class="champ-calibrable ${fixe ? 'fixe' : ''}">
        <span class="champ-titre">${spec.libelle}</span>
        <input data-calibrable="${cle}" type="number" step="any"
               min="${spec.min}" max="${spec.max}"
               value="${profil.calibrable[cle]}" ${fixe ? 'readonly' : ''}>
        <span class="champ-bornes">${spec.min} à ${spec.max}</span>
        <span class="champ-aide">${spec.aide}</span>
      </label>`;
    }).join('');

  $('liste-verrouilles').innerHTML = Object.entries(profil.verrouille)
    .map(([cle, spec]) => `
      <div>
        <dt>${cle.replace(/_/g, ' ')}<code>${JSON.stringify(spec.valeur)}</code></dt>
        <dd>${spec.raison}</dd>
      </div>`).join('');
}

/* Un message de succes qui survit a une saisie suivante ment sur l'etat reel :
   il faut l'effacer des que la valeur change, y compris quand le navigateur bloque
   la soumission au titre des bornes du champ. */
$('form-profil').addEventListener('input', () => {
  $('profil-message').textContent = '';
});

$('form-profil').onsubmit = async (evenement) => {
  evenement.preventDefault();
  const calibrable = {};
  [...document.querySelectorAll('[data-calibrable]')].forEach((champ) => {
    calibrable[champ.dataset.calibrable] = Number(champ.value);
  });
  try {
    const profil = await api('/api/profil', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        laboratoire: $('p-laboratoire').value, site: $('p-site').value,
        scanner: $('p-scanner').value, coloration: $('p-coloration').value,
        calibrable,
      }),
    });
    $('profil-message').textContent =
      `Profil enregistre. Nouvelle empreinte : ${profil.empreinte}. `
      + "Elle figurera dans les comptes rendus produits desormais.";
    $('profil-message').className = 'note';
    chargerProfil();
  } catch (erreur) {
    $('profil-message').textContent = erreur.message;
    $('profil-message').className = 'note avertissement';
  }
};

// ---------------------------------------------------------------- grille

/* Grille de couverture. La machine balaie la lame en deux passes ; l'humain aussi
   doit pouvoir attester qu'il n'a rien saute. Une case cochee dit « j'ai regarde
   ici », et le compteur dit ce qu'il reste. C'est l'Area Grid de FullFocus. */
const COTE_GRILLE = 6;

function basculerGrille() {
  etat.grille = etat.grille ? null : { vues: new Set() };
  $('outil-grille').classList.toggle('actif', !!etat.grille);
  $('grille-couverture').hidden = !etat.grille;
  majCouverture();
  dessiner();
}

function majCouverture() {
  if (!etat.grille) return;
  const total = COTE_GRILLE * COTE_GRILLE;
  $('grille-couverture').textContent =
    `${etat.grille.vues.size}/${total} zones parcourues`;
  $('grille-couverture').classList.toggle('complete',
                                          etat.grille.vues.size === total);
}

function dessinerGrille() {
  if (!etat.grille || !etat.infos) return;
  const pas = etat.infos.largeur / COTE_GRILLE;
  const pasY = etat.infos.hauteur / COTE_GRILLE;
  for (let ligne = 0; ligne < COTE_GRILLE; ligne += 1) {
    for (let colonne = 0; colonne < COTE_GRILLE; colonne += 1) {
      const x = (colonne * pas - etat.vue.x) * etat.vue.echelle;
      const y = (ligne * pasY - etat.vue.y) * etat.vue.echelle;
      const l = pas * etat.vue.echelle;
      const hh = pasY * etat.vue.echelle;
      const vue = etat.grille.vues.has(`${ligne}:${colonne}`);
      contexte.fillStyle = vue ? 'rgba(108, 191, 138, .12)'
        : 'rgba(224, 160, 32, .08)';
      contexte.fillRect(x, y, l, hh);
      contexte.strokeStyle = vue ? 'rgba(108, 191, 138, .5)'
        : 'rgba(255, 255, 255, .18)';
      contexte.lineWidth = 1;
      contexte.strokeRect(x, y, l, hh);
    }
  }
}

$('outil-grille').onclick = basculerGrille;

// ---------------------------------------------------------------- onglets

/* Chaque bloc appartient a un onglet. La repartition suit la question posee :
   qu'est-ce que le modele conclut, sur quoi il se fonde, et que decide-t-on. */
const ONGLETS = {"resultat": ["bloc-score", "bloc-confiance", "bloc-verdict", "bloc-regions"], "explication": ["bloc-affichage", "bloc-incertitude", "bloc-gradcam", "bloc-similaires"], "decision": ["bloc-decision", "bloc-limites"]};

function montrerOnglet(nom) {
  etat.onglet = nom;
  [...document.querySelectorAll('#onglets button')].forEach((b) =>
    b.classList.toggle('actif', b.dataset.onglet === nom));
  Object.entries(ONGLETS).forEach(([onglet, blocs]) => {
    blocs.forEach((id) => {
      const bloc = $(id);
      if (!bloc) return;
      // Un bloc masque par l'assistance le reste : l'onglet ne le ressuscite pas.
      bloc.classList.toggle('hors-onglet', onglet !== nom);
    });
  });
}

[...document.querySelectorAll('#onglets button')].forEach((bouton) => {
  bouton.onclick = () => montrerOnglet(bouton.dataset.onglet);
});

// ---------------------------------------------------------------- annotations

/* Les annotations vivent au serveur, jamais dans la page : une trace de lecture qui
   disparait au rechargement n'est pas une trace. Chacune porte son auteur et son
   horodatage, comme chez FullFocus ou survoler un point les affiche. */
async function chargerAnnotations() {
  if (!etat.lame) return;
  const registre = await api(`/api/annotations/${cheminLame(etat.lame)}`)
    .catch(() => ({ total: 0, annotations: [] }));
  etat.annotations = registre.annotations;
  const liste = $('liste-annotations');
  $('annotations-vides').hidden = registre.total > 0;
  liste.innerHTML = registre.annotations.map((marque) => {
    const quand = marque.horodatage.replace('T', ' ').replace('+00:00', '');
    const mesure = marque.mesure_um ? ` — ${Math.round(marque.mesure_um)} µm` : '';
    return `<li data-id="${marque.id}">
      <span class="annot-type">${marque.libelle_type}${mesure}</span>
      ${marque.texte ? `<span class="annot-texte">${marque.texte}</span>` : ''}
      <span class="annot-signature">${marque.auteur} · ${quand}</span>
      <button class="annot-retirer" title="Retirer (la trace est conservee)">×</button>
    </li>`;
  }).join('');
  [...liste.querySelectorAll('.annot-retirer')].forEach((bouton) => {
    bouton.onclick = async (evenement) => {
      evenement.stopPropagation();
      await api(`/api/annotations/${bouton.closest('li').dataset.id}`,
                { method: 'DELETE' });
      chargerAnnotations();
      dessiner();
    };
  });
  [...liste.querySelectorAll('li')].forEach((ligne) => {
    ligne.onclick = () => {
      const marque = etat.annotations.find((a) => a.id == ligne.dataset.id);
      if (!marque) return;
      const [x, y] = marque.geometrie.points[0];
      etat.vue.x = x - toile.width / (2 * etat.vue.echelle);
      etat.vue.y = y - toile.height / (2 * etat.vue.echelle);
      contraindreVue(); rendre();
    };
  });
  dessiner();
}

async function poserAnnotation(type, geometrie, texte, mesure) {
  await api('/api/annotations', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ lame: etat.lame, type, geometrie,
                           texte: texte || null, mesure_um: mesure || null }),
  });
  chargerAnnotations();
}

function dessinerAnnotations() {
  (etat.annotations || []).forEach((marque) => {
    const points = marque.geometrie.points.map(([lx, ly]) =>
      [(lx - etat.vue.x) * etat.vue.echelle, (ly - etat.vue.y) * etat.vue.echelle]);
    contexte.strokeStyle = '#4fc3f7'; contexte.lineWidth = 2;
    if (points.length > 1) {
      contexte.beginPath();
      contexte.moveTo(...points[0]);
      points.slice(1).forEach((p) => contexte.lineTo(...p));
      contexte.stroke();
    }
    const [x, y] = points[0];
    contexte.fillStyle = marque.type === 'note' ? '#e0a020' : '#4fc3f7';
    contexte.beginPath(); contexte.arc(x, y, 6, 0, 2 * Math.PI); contexte.fill();
    contexte.strokeStyle = '#0c0e12'; contexte.lineWidth = 2; contexte.stroke();
  });
}

/* Capture du champ courant. Le compte rendu etait en texte pur : un pathologiste
   illustre ce qu'il decrit. */
$('outil-capture').onclick = () => {
  const lien = document.createElement('a');
  lien.download = `champ_${etat.lame.replace(/[\\/]/g, '_')}_`
    + `${Math.round(etat.vue.x)}_${Math.round(etat.vue.y)}.png`;
  lien.href = toile.toDataURL('image/png');
  lien.click();
};

// ---------------------------------------------------------------- mesure

/* Mesure de distance a la regle. Les coordonnees sont prises dans le repere de la
   LAME, pas de l'ecran : la mesure reste juste quel que soit le zoom, et la
   rotation d'affichage ne la fausse pas. */
function installerMesure() {
  const bouton = $('outil-mesure');
  const sortie = $('mesure-valeur');
  let depart = null;

  const activer = (actif) => {
    etat.mesure = actif ? { depart: null, arrivee: null } : null;
    bouton.classList.toggle('actif', actif);
    toile.style.cursor = actif ? 'crosshair' : '';
    if (!actif) { sortie.hidden = true; dessiner(); }
  };

  bouton.onclick = () => activer(!etat.mesure);
  const RACCOURCIS = { m: 'outil-mesure', p: 'outil-point',
                       n: 'outil-note', e: 'outil-capture',
                       g: 'outil-grille' };
  document.addEventListener('keydown', (evenement) => {
    if (/input|textarea|select/i.test(evenement.target.tagName)) return;
    const cible = RACCOURCIS[evenement.key.toLowerCase()];
    if (!cible) return;
    evenement.preventDefault();
    if (cible === 'outil-mesure') activer(!etat.mesure);
    else $(cible).click();
  });

  ['point', 'note'].forEach((type) => {
    $(`outil-${type}`).onclick = () => {
      etat.outil = etat.outil === type ? null : type;
      [...document.querySelectorAll('#outils-vue button[data-outil]')].forEach((b) =>
        b.classList.toggle('actif', b.dataset.outil === etat.outil));
      toile.style.cursor = etat.outil ? 'crosshair' : '';
    };
  });

  toile.addEventListener('pointerdown', (evenement) => {
    if (etat.grille && !etat.outil && !etat.mesure) {
      const rect = toile.getBoundingClientRect();
      const r = ratioPixel();
      const [lx, ly] = ecranVersLame((evenement.clientX - rect.left) * r,
                                     (evenement.clientY - rect.top) * r);
      const colonne = Math.floor(lx / (etat.infos.largeur / COTE_GRILLE));
      const ligne = Math.floor(ly / (etat.infos.hauteur / COTE_GRILLE));
      if (ligne >= 0 && colonne >= 0
          && ligne < COTE_GRILLE && colonne < COTE_GRILLE) {
        const cle = `${ligne}:${colonne}`;
        if (etat.grille.vues.has(cle)) etat.grille.vues.delete(cle);
        else etat.grille.vues.add(cle);
        majCouverture(); dessiner();
      }
      return;
    }
    if (etat.outil === 'point' || etat.outil === 'note') {
      evenement.stopPropagation();
      const rect = toile.getBoundingClientRect();
      const r = ratioPixel();
      const position = ecranVersLame((evenement.clientX - rect.left) * r,
                                     (evenement.clientY - rect.top) * r);
      const texte = etat.outil === 'note'
        ? prompt('Note sur ce champ :') : null;
      if (etat.outil === 'note' && !texte) return;
      poserAnnotation(etat.outil, { points: [position] }, texte);
      return;
    }
    if (!etat.mesure) return;
    evenement.stopPropagation();
    const rect = toile.getBoundingClientRect();
    const r = ratioPixel();
    depart = ecranVersLame((evenement.clientX - rect.left) * r,
                           (evenement.clientY - rect.top) * r);
    etat.mesure = { depart, arrivee: depart };
    dessiner();
  }, true);

  toile.addEventListener('pointermove', (evenement) => {
    if (!etat.mesure || !depart) return;
    const rect = toile.getBoundingClientRect();
    const r = ratioPixel();
    etat.mesure.arrivee = ecranVersLame((evenement.clientX - rect.left) * r,
                                        (evenement.clientY - rect.top) * r);
    const [x0, y0] = etat.mesure.depart;
    const [x1, y1] = etat.mesure.arrivee;
    const pixels = Math.hypot(x1 - x0, y1 - y0);
    const mpp = etat.infos?.microns_par_pixel;
    if (!mpp) {
      sortie.textContent = `${Math.round(pixels)} px — echelle inconnue`;
    } else {
      const microns = pixels * mpp;
      /* Les seuils de stadification sont rappeles a cote de la mesure : c'est la
         seule chose que le praticien cherche en mesurant un foyer. */
      const seuil = microns <= 200 ? ' · ≤ 0,2 mm'
        : microns <= 2000 ? ' · 0,2 à 2 mm' : ' · > 2 mm';
      sortie.textContent = (microns >= 1000
        ? `${nombre(microns / 1000, 2)} mm` : `${Math.round(microns)} µm`) + seuil;
    }
    sortie.hidden = false;
    dessiner();
  }, true);

  toile.addEventListener('pointerup', (evenement) => {
    if (!etat.mesure) return;
    evenement.stopPropagation();
    // Une mesure qu'on ne garde pas se refait ; on la verse au registre.
    if (etat.mesure.depart && etat.mesure.arrivee && depart) {
      const [x0, y0] = etat.mesure.depart;
      const [x1, y1] = etat.mesure.arrivee;
      const pixels = Math.hypot(x1 - x0, y1 - y0);
      const mpp = etat.infos?.microns_par_pixel;
      if (pixels > 4) {
        poserAnnotation('mesure', { points: [etat.mesure.depart, etat.mesure.arrivee] },
                        null, mpp ? pixels * mpp : null);
      }
    }
    depart = null;
  }, true);
}

function dessinerMesure() {
  if (!etat.mesure || !etat.mesure.depart || !etat.mesure.arrivee) return;
  const point = ([lx, ly]) => [(lx - etat.vue.x) * etat.vue.echelle,
                               (ly - etat.vue.y) * etat.vue.echelle];
  const [ax, ay] = point(etat.mesure.depart);
  const [bx, by] = point(etat.mesure.arrivee);
  contexte.strokeStyle = '#4fc3f7';
  contexte.lineWidth = 2;
  contexte.beginPath();
  contexte.moveTo(ax, ay); contexte.lineTo(bx, by);
  contexte.stroke();
  [[ax, ay], [bx, by]].forEach(([x, y]) => {
    contexte.beginPath(); contexte.arc(x, y, 4, 0, 2 * Math.PI);
    contexte.fillStyle = '#4fc3f7'; contexte.fill();
  });
}

// ---------------------------------------------------------------- interactions

let deplacement = null;

toile.addEventListener('mousedown', (evenement) => {
  deplacement = { x: evenement.clientX, y: evenement.clientY,
                  vx: etat.vue.x, vy: etat.vue.y };
  toile.classList.add('deplacement');
});

window.addEventListener('mousemove', (evenement) => {
  if (etat.infos) {
    const rect = toile.getBoundingClientRect();
    const r = ratioPixel();
    const [lx, ly] = ecranVersLame((evenement.clientX - rect.left) * r,
                                   (evenement.clientY - rect.top) * r);
    if (lx >= 0 && ly >= 0 && lx < etat.infos.largeur && ly < etat.infos.hauteur) {
      const mpp = etat.infos.microns_par_pixel;
      $('lecture-curseur').textContent = mpp
        ? `${Math.round(lx * mpp)} ; ${Math.round(ly * mpp)} µm`
        : `${Math.round(lx)} ; ${Math.round(ly)} px`;
    }
  }
  if (!deplacement) return;
  etat.vue.x = deplacement.vx - (evenement.clientX - deplacement.x) / etat.vue.echelle;
  etat.vue.y = deplacement.vy - (evenement.clientY - deplacement.y) / etat.vue.echelle;
  contraindreVue();
  rendre();
});

window.addEventListener('mouseup', (evenement) => {
  // Un clic sans deplacement demande l'explication de la tuile ; un glisser deplace la
  // vue. Le seuil de 3 px evite qu'un tremblement de souris annule le clic.
  if (deplacement && etat.assistanceActive) {
    const bouge = Math.hypot(evenement.clientX - deplacement.x,
                             evenement.clientY - deplacement.y);
    if (bouge < 3) {
      const rect = toile.getBoundingClientRect();
      const r = ratioPixel();
      const [sx, sy] = ecranVersLame((evenement.clientX - rect.left) * r,
                                     (evenement.clientY - rect.top) * r);
      const lx = sx;
      const ly = sy;
      expliquerTuile(lx, ly);
      chercherSimilaires(lx, ly);
    }
  }
  deplacement = null;
  toile.classList.remove('deplacement');
});

toile.addEventListener('wheel', (evenement) => {
  evenement.preventDefault();
  const rect = toile.getBoundingClientRect();
  const r = ratioPixel();
  const sx = (evenement.clientX - rect.left) * r;
  const sy = (evenement.clientY - rect.top) * r;
  const lx = etat.vue.x + sx / etat.vue.echelle;
  const ly = etat.vue.y + sy / etat.vue.echelle;
  // 1,2 par cran : valeur par defaut d'OpenSeadragon (zoomPerScroll).
  const facteur = evenement.deltaY < 0 ? 1.2 : 1 / 1.2;
  etat.vue.echelle = Math.max(0.01, Math.min(etat.vue.echelle * facteur, 8));
  etat.vue.x = lx - sx / etat.vue.echelle;
  etat.vue.y = ly - sy / etat.vue.echelle;
  contraindreVue();
  rendre();
}, { passive: false });

$('minimap').addEventListener('click', (evenement) => {
  const image = $('minimap-image');
  const rect = image.getBoundingClientRect();
  const lx = ((evenement.clientX - rect.left) / rect.width) * etat.infos.largeur;
  const ly = ((evenement.clientY - rect.top) / rect.height) * etat.infos.hauteur;
  etat.vue.x = lx - toile.width / (2 * etat.vue.echelle);
  etat.vue.y = ly - toile.height / (2 * etat.vue.echelle);
  contraindreVue();
  rendre();
});

$('lame-precedente').onclick = () => ouvrirLame(etat.index - 1);
$('lame-suivante').onclick = () => ouvrirLame(etat.index + 1);

window.addEventListener('keydown', (evenement) => {
  if (evenement.target.matches('input, textarea, select')) return;
  if (evenement.key === 'a' || evenement.key === 'A') {
    // Exigence reglementaire, pas commodite : les notices Paige et Ibex demandent que
    // la sortie du modele puisse etre retiree pour un reexamen sans obstruction.
    etat.couchesVisibles = !etat.couchesVisibles;
    dessiner();
  } else if (evenement.key === 'ArrowLeft') {
    ouvrirLame(etat.index - 1);
  } else if (evenement.key === 'ArrowRight') {
    ouvrirLame(etat.index + 1);
  }
});

window.addEventListener('resize', () => {
  if (!etat.infos) return;
  const rect = toile.getBoundingClientRect();
  toile.width = rect.width; toile.height = rect.height;
  rendre();
});

installerCadran();

demarrer().catch((erreur) => {
  document.body.insertAdjacentHTML('afterbegin',
    `<div style="padding:14px;background:#c83a3a;color:#fff">
       Demarrage impossible : ${erreur.message}</div>`);
});
