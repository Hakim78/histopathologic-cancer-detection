/*
  Pathos Pro : logique d'interface.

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
// Fond peint autour de la lame : la couleur du verre, comme FullFocus, identique a --fond-image.
const FOND_IMAGE = '#F7F7F8';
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
   coordonnee de souris (exprimee en pixels CSS) y est convertie. */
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
   declare. C'est la seule façon d'avoir un journal qui nomme la bonne personne sur un
   poste partage : jusqu'ici il enregistrait le compte Windows ouvert. */
/* Ecran de chargement : un message, ou null pour l'effacer. Le fondu est court,
   c'est un chemin frequent. */
function splash(message) {
  const ecran = $('splash');
  if (message === null) {
    ecran.classList.add('disparait');
    setTimeout(() => { ecran.hidden = true; ecran.classList.remove('disparait'); }, 260);
    return;
  }
  $('splash-message').textContent = message;
  ecran.hidden = false;
}

async function ouvrirAccueil() {
  splash('Chargement du modèle et des dossiers…');
  const info = await api('/api/accueil');
  $('accueil-cas').textContent = info.cas;
  $('accueil-lames').textContent = info.lames;
  $('accueil-incomplets').textContent = info.cas_incomplets;
  $('accueil-incomplets').classList.toggle('alerte', info.cas_incomplets > 0);
  $('accueil-systeme').textContent =
    `A défaut, le journal enregistrerait le compte du poste : ${info.operateur_systeme}.`;
  $('accueil-modele').textContent = info.modele.parametres
    ? `Modèle ${info.modele.empreinte} · `
      + `${info.modele.parametres.toLocaleString('fr')} parametres, `
      + `${info.modele.conforme ? 'conforme' : 'ECART'} aux valeurs publiées.`
    : 'Modèle non charge.';
  $('accueil-usage').textContent = info.destination_usage;
  splash(null);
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
  splash('Préparation de la liste de travail…');

  const infos = await api('/api/etat');
  $('destination-usage').textContent = infos.destination_usage;

  const pastille = $('etat-modele');
  const conforme = infos.modele.conformite && infos.modele.conformite.conforme;
  pastille.textContent = infos.modele.charge
    ? `modèle ${infos.modele.empreinte}` : 'modèle absent';
  pastille.classList.add(conforme ? 'conforme' : 'ecart');
  pastille.title = conforme
    ? `${infos.modele.parametres.toLocaleString('fr')} paramètres, conforme aux valeurs publiées`
    : `Écarts : ${(infos.modele.conformite?.ecarts || []).join(' ; ')}`;

  chargerMoteurs().catch(() => {});

  await chargerListeLames();

  await chargerLimites();
  installerMesure();
  peuplerListeLames();
  splash(null);
  if (etat.lames.length) ouvrirLame(0);
  surveillerArrivees();
}

/* La liste de travail vient du serveur, cas par cas, avec le statut de chaque lame.
   Elle est rechargee telle quelle quand une lame nouvelle arrive du scanner. */
async function chargerListeLames() {
  const { cas } = await api('/api/cas');
  etat.cas = await Promise.all(cas.map(async (resume) => {
    if (resume.lames <= 1) {
      return Object.assign({}, resume, {
        feuilles: [{ nom: resume.identifiant, libelle: resume.libelle || resume.identifiant,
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
  /* Le statut de chaque lame vient du journal, pas d'une valeur codee en dur :
     sans cela, un simple rechargement de page ramenait tous les cas a « A lire »,
     lames analysees et signees comprises. */
  await Promise.all(etat.lames.map(async (feuille) => {
    const statut = await api(`/api/statut/${cheminLame(feuille.nom)}`).catch(() => null);
    if (!statut) return;
    feuille.statut = statut.statut;
    feuille.statut_libelle = statut.libelle;
    feuille.analysee = statut.statut !== 'a_lire';
  }));
}

/* Le scanner depose ses lames sans prevenir. On interroge la surveillance du dossier
   toutes les trente secondes et, quand une lame nouvelle est prete, on recharge la
   liste de travail et on le dit. Rien n'est analyse tout seul : la lame arrive, c'est
   tout. */
let arriveesConnues = null;
function surveillerArrivees() {
  const verifier = async () => {
    if (document.hidden) return;
    try {
      const s = await api('/api/surveillance');
      if (!s.active) return;
      const pretes = (s.arrivees || []).filter((a) => a.prete).map((a) => a.lame);
      const cle = pretes.join('|');
      if (arriveesConnues === null) { arriveesConnues = cle; return; }
      if (cle === arriveesConnues) return;
      arriveesConnues = cle;
      await chargerListeLames();
      peuplerListeLames();
      const note = $('arrivees-note');
      if (note) {
        note.textContent = pretes.length === 1
          ? `1 lame arrivée du scanner : ${pretes[0]}`
          : `${pretes.length} lames arrivées du scanner depuis l'ouverture`;
        note.hidden = false;
      }
    } catch (erreur) {
      // Serveur occupe par une analyse : on reessaie au prochain tour.
    }
  };
  setInterval(verifier, 30000);
  verifier();
}

function peuplerListeLames() {
  const liste = $('liste-lames');
  liste.innerHTML = '';
  let index = 0;
  let enteteOuvertes = false;

  etat.cas.forEach((dossier) => {
    /* Les lames ouvertes a la main forment leur propre groupe, en fin de liste :
       elles ne viennent pas du scanner et se retirent d'un geste. */
    if (dossier.ouverte && !enteteOuvertes) {
      enteteOuvertes = true;
      const entete = document.createElement('li');
      entete.className = 'entete-cas ouvertes';
      entete.innerHTML = '<span class="cas-identifiant">Ouvertes à la main</span>'
        + '<span class="cas-tissu">depuis un disque de ce poste</span>';
      liste.appendChild(entete);
    }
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
      // Une vignette refusee par le lecteur : la ligne le dit avant le clic.
      element.querySelector('.vignette').onerror = () => {
        element.classList.add('illisible');
        element.title = 'Lame illisible par le lecteur : ouvrir pour lire le motif';
      };
      if (dossier.ouverte) {
        element.title = dossier.chemin;
        if (dossier.disponible === false) {
          // Cle debranchee, partage indisponible : la lame reste listee, en retrait.
          element.classList.add('absente');
          element.title = `Fichier absent : ${dossier.chemin}. Le disque est-il branché ?`;
        }
        const retirer = document.createElement('button');
        retirer.type = 'button';
        retirer.className = 'retirer';
        retirer.title = 'Retirer de la liste (le fichier reste sur le disque)';
        retirer.innerHTML = '&times;';
        retirer.onclick = (evenement) => { evenement.stopPropagation(); retirerLame(dossier); };
        element.appendChild(retirer);
      }
      liste.appendChild(element);
      index += 1;
    });
  });

  /* La liste a pu etre reconstruite pendant qu'une lame est ouverte, par une arrivee
     du scanner ou une ouverture a la main : on retrouve sa ligne par son nom, jamais
     par une position qui a pu glisser. */
  if (etat.lame) {
    const position = etat.lames.findIndex((feuille) => feuille.nom === etat.lame);
    if (position >= 0) {
      etat.index = position;
      const ligne = liste.querySelector(`li[data-position="${position}"]`);
      if (ligne) ligne.classList.add('active');
      $('position-lame').textContent = `${position + 1} / ${etat.lames.length}`;
      $('lame-precedente').disabled = position === 0;
      $('lame-suivante').disabled = position === etat.lames.length - 1;
    }
  }
}

/* Retirer une lame ouverte a la main : elle quitte la liste, son fichier et son
   journal restent. Si c'etait la lame ouverte, la suivante prend sa place. */
async function retirerLame(dossier) {
  try {
    await api(`/api/ouvrir/${cheminLame(dossier.libelle)}`, { method: 'DELETE' });
  } catch (erreur) {
    return;
  }
  const etaitOuverte = etat.lame === dossier.identifiant;
  await chargerListeLames();
  if (etaitOuverte) {
    etat.lame = null;
    etat.infos = null;
    imageCourante = null;
  }
  peuplerListeLames();
  if (etaitOuverte) {
    if (etat.lames.length) ouvrirLame(Math.min(etat.index, etat.lames.length - 1));
    else {
      $('fil-ariane').textContent = 'aucune lame ouverte';
      $('position-lame').textContent = '…';
      contexte.setTransform(1, 0, 0, 1, 0, 0);
      contexte.fillStyle = FOND_IMAGE;
      contexte.fillRect(0, 0, toile.width, toile.height);
    }
  }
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
  // Jeton de cette ouverture : si une autre lame est demandee pendant une attente,
  // celle-ci n'a plus la parole et ne doit plus rien ecrire a l'ecran.
  const jeton = etat.ouvertureLame;
  $('chargement-lame').hidden = false;

  [...document.querySelectorAll('#liste-lames li[data-position]')].forEach((el) =>
    el.classList.toggle('active', Number(el.dataset.position) === index));

  let infos;
  try {
    infos = await api(`/api/lame/${cheminLame(etat.lame)}`);
  } catch (erreur) {
    if (jeton !== etat.ouvertureLame) return;
    montrerLameIllisible(index, erreur.message);
    return;
  }
  if (jeton !== etat.ouvertureLame) return;
  etat.infos = infos;
  /* Les dimensions en pixels n'interessent personne en clinique. A cette place
     doivent figurer le cas, la lame et son statut. */
  const feuille = etat.lames[index];
  const dossier = etat.cas.find((c) => c.feuilles.includes(feuille));
  const statut = await api(`/api/statut/${cheminLame(etat.lame)}`).catch(() => null);
  if (jeton !== etat.ouvertureLame) return;
  // Une lame isolee porte le meme nom comme cas et comme lame : l'ecrire deux fois
  // n'apprend rien.
  const nomCas = dossier ? (dossier.libelle || dossier.identifiant) : etat.lame;
  $('fil-ariane').innerHTML =
    `<span class="ariane-cas">${nomCas}</span>`
    + (feuille.libelle === nomCas ? ''
       : `<span class="ariane-lame">${feuille.libelle}</span>`)
    + (statut ? `<span class="ariane-statut ${statut.statut}">${statut.libelle}</span>` : '')
    + `<span class="ariane-taille">${etat.infos.largeur} × ${etat.infos.hauteur} px</span>`;
  $('position-lame').textContent = `${index + 1} / ${etat.lames.length}`;
  $('lame-precedente').disabled = index === 0;
  $('lame-suivante').disabled = index === etat.lames.length - 1;

  $('minimap-image').hidden = false;
  $('minimap-image').src = `/api/vignette/${cheminLame(etat.lame)}?cote=400`;

  // Retour a l'état neuf : l'assistance doit etre reactivee lame par lame.
  etat.analyse = null;
  etat.assistanceActive = false;
  ['bloc-score', 'bloc-confiance', 'bloc-verdict', 'bloc-regions', 'bloc-affichage',
   'bloc-incertitude', 'bloc-gradcam', 'bloc-similaires', 'bloc-decision'].forEach((id) => { $(id).hidden = true; });
  $('similaires-vide').hidden = false;
  $('similaires-contenu').hidden = true;
  $('gradcam-vide').hidden = false;
  $('gradcam-contenu').hidden = true;
  relecture.file = [];
  relecture.position = -1;
  etat.tuileRelecture = null;
  $('parcours-demarrer').hidden = true;
  $('parcours-relecture').hidden = true;
  $('bloc-activation').hidden = false;
  $('impression-prealable').value = '';
  $('bouton-activer').disabled = true;
  $('bouton-activer').textContent = "Activer l'assistance";
  $('barre-progression').hidden = true;
  $('etat-decision').textContent = 'Aucune décision enregistrée.';
  $('compte-rendu-statut').textContent = 'en attente de décision';
  $('compte-rendu-statut').classList.remove('pret');
  document.querySelectorAll('.issue').forEach((b) => b.classList.remove('retenue'));
  $('alertes-qualite').hidden = true;
  ['m-tuiles', 'm-relire', 'm-duree', 'm-coloration']
    .forEach((id) => { $(id).textContent = '…'; });

  chargerEtiquette().then(lireCodeEtiquette);
  chargerAnnotations();

  const alertes = [];
  if (etat.infos.topographie_reelle === false) {
    alertes.push("Dossier de tuiles : la disposition affichée est une commodite, "
      + "elle ne restitue pas la topographie réelle de la lame.");
  }
  if (etat.infos.metadonnees_sensibles?.length) {
    alertes.push(`Métadonnées potentiellement identifiantes dans le fichier : `
      + `${etat.infos.metadonnees_sensibles.join(', ')}.`);
  }
  afficherAlertes(alertes);

  appliquerRotation(0);
  ajusterVue();
  construirePaliers();
  rendre();
}

/* Une lame que le lecteur refuse ne doit ni figer le voile de chargement ni laisser
   l'ecran de la lame precedente en place : l'echec se lit, avec le motif du lecteur,
   et la ligne de la liste le porte. */
function montrerLameIllisible(index, motif) {
  const feuille = etat.lames[index];
  etat.infos = null;
  etat.analyse = null;
  etat.assistanceActive = false;
  imageCourante = null;
  $('chargement-lame').hidden = true;
  const dossier = etat.cas.find((c) => c.feuilles.includes(feuille));
  const nomCas = dossier ? (dossier.libelle || dossier.identifiant) : etat.lame;
  $('fil-ariane').innerHTML =
    `<span class="ariane-cas">${nomCas}</span>`
    + (feuille.libelle === nomCas ? '' : `<span class="ariane-lame">${feuille.libelle}</span>`)
    + '<span class="ariane-statut illisible">illisible</span>';
  $('position-lame').textContent = `${index + 1} / ${etat.lames.length}`;
  $('lame-precedente').disabled = index === 0;
  $('lame-suivante').disabled = index === etat.lames.length - 1;
  $('minimap-image').removeAttribute('src');
  $('minimap-image').hidden = true;      // pas d'image cassee a la place de la vue d'ensemble
  ['bloc-score', 'bloc-confiance', 'bloc-verdict', 'bloc-regions', 'bloc-affichage',
   'bloc-incertitude', 'bloc-gradcam', 'bloc-similaires', 'bloc-decision',
   'bloc-activation', 'parcours-demarrer', 'parcours-relecture', 'barre-progression']
    .forEach((id) => { $(id).hidden = true; });
  const ligne = document.querySelector(`#liste-lames li[data-position="${index}"]`);
  if (ligne) ligne.classList.add('illisible');
  contexte.setTransform(1, 0, 0, 1, 0, 0);
  contexte.fillStyle = FOND_IMAGE;
  contexte.fillRect(0, 0, toile.width, toile.height);
  afficherAlertes([`Lame illisible par le lecteur. ${motif}`]);
}

function afficherAlertes(alertes) {
  const zone = $('alertes-qualite');
  if (!alertes.length) { zone.hidden = true; return; }
  zone.innerHTML = alertes.map((a) => `<div>${a}</div>`).join('');
  zone.hidden = false;
}

// ---------------------------------------------------------------- vue et rendu

function ajusterVue() {
  if (!etat.infos) return;               // aucune lame lisible ouverte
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
  if (!etat.infos) { dessiner(); return; }   // rien a charger sans lame lisible
  dessiner();
  minuterieRendu = setTimeout(chargerRegion, 90);   // on ne bombarde pas le serveur
  majMinimap();
  majEchelle();
}

async function chargerRegion() {
  if (!etat.infos) return;

  /* La requete porte des entiers, la vue des reels. On MEMORISE la geometrie
     effectivement demandee et on dessine l'image a cette place-la, au lieu de
     l'etirer sur toute la toile en supposant qu'elle coincide. C'est cet ecart :
     jusqu'a un demi-pixel de lame, soit quatre pixels ecran au grossissement 8 :
     qui decalait les carres de la carte de chaleur au zoom. */
  /* La vue peut deborder de la lame d'une demi-fenetre (pour centrer une tuile de
     bord), mais la REQUETE, elle, reste dans la lame : un dossier de tuiles ne sait
     pas servir des coordonnees negatives, et l'image revenait decalee, avec un
     bandeau noir a la place du tissu. On demande l'intersection vue/lame et on la
     dessine exactement la ou elle est. */
  const x = Math.max(0, Math.floor(etat.vue.x));
  const y = Math.max(0, Math.floor(etat.vue.y));
  const xFin = Math.min(etat.infos.largeur,
                        Math.ceil(etat.vue.x + toile.width / etat.vue.echelle) + 1);
  const yFin = Math.min(etat.infos.hauteur,
                        Math.ceil(etat.vue.y + toile.height / etat.vue.echelle) + 1);
  const largeur = Math.max(1, xFin - x);
  const hauteur = Math.max(1, yFin - y);

  /* Jamais plus de pixels que la region n'en contient : demander au serveur
     d'agrandir une region de 135 pixels en 1600 ne cree aucune information, cela
     ne fait qu'interpoler avant l'affichage. Au-dela du 1:1, on laisse le canevas
     agrandir, ce qu'il fait mieux et sans aller-retour reseau. */
  const sortie = Math.min(Math.ceil(largeur * etat.vue.echelle), largeur, 2048);

  const url = `/api/region/${cheminLame(etat.lame)}`
    + `?x=${x}&y=${y}&largeur=${largeur}&hauteur=${hauteur}&sortie=${sortie}`;

  const image = new Image();
  // Une image de la lame precedente encore en vol ne doit ni s'afficher ni lever
  // le voile : on retient la lame demandee et on compare a l'arrivee.
  const lameDemandee = etat.lame;
  image.onload = () => {
    if (lameDemandee !== etat.lame) return;
    image.lameX = x; image.lameY = y;
    image.lameLargeur = largeur; image.lameHauteur = hauteur;
    imageCourante = image;
    $('chargement-lame').hidden = true;
    dessiner();
  };
  image.onerror = () => { if (lameDemandee === etat.lame) $('chargement-lame').hidden = true; };
  image.src = url;
}

function dessiner() {
  contexte.setTransform(1, 0, 0, 1, 0, 0);
  // Meme teinte que le fond de la zone image : la toile ne doit pas se voir.
  contexte.fillStyle = FOND_IMAGE;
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
       qui suggerent un damier absent du tissu : ce n'est pas plus honnete qu'un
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
  dessinerRelecture();
  majLegendeImage();
}

/* La legende suit exactement la condition de dessin des couches : des qu'une
   couleur est posee sur le tissu, son echelle est a l'ecran, quel que soit
   l'onglet ouvert a droite. */
function majLegendeImage() {
  const visible = etat.assistanceActive && etat.couchesVisibles && etat.mode !== 'aucun';
  const legende = $('legende-image');
  legende.hidden = !visible;
  if (!visible) return;
  const choix = document.querySelector('input[name="mode"]:checked');
  const libelle = choix ? choix.parentElement.textContent.trim() : '';
  $('legende-image-titre').textContent = libelle
    ? `${libelle} · probabilité de métastase` : 'Probabilité de métastase';
}

/* La tuile en cours de relecture porte un anneau : sans lui, le saut de vue ne dit
   pas quoi regarder. Violet de selection, hors de l'échelle des couches : c'est un
   curseur, pas une classe. */
function dessinerRelecture() {
  const tuile = etat.tuileRelecture;
  if (!tuile || !etat.assistanceActive) return;
  const x = (tuile.x - etat.vue.x) * etat.vue.echelle;
  const y = (tuile.y - etat.vue.y) * etat.vue.echelle;
  const cote = tuile.cote * etat.vue.echelle;
  contexte.save();
  contexte.strokeStyle = 'rgba(91, 63, 184, .95)';
  contexte.lineWidth = 3;
  contexte.setLineDash([7, 5]);
  contexte.strokeRect(x - 3, y - 3, cote + 6, cote + 6);
  contexte.restore();
}

/* Attenue tout SAUF les regions retenues, au lieu de poser une teinte par-dessus.
   Consequence : la zone que le pathologiste doit juger garde son aspect H&E exact,
   et aucune couleur artificielle ne se superpose au tissu diagnostique. C'est le
   choix de Paige, et il est meilleur que la carte de chaleur : on voit le tissu la
   ou il compte, on ne le voit plus la ou il ne compte pas. */
function attenuerHorsRegions(tuilesRetenues) {
  if (!imageCourante || !tuilesRetenues.length) return;

  contexte.save();
  // Voile sur toute la vue.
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
    texte.textContent = 'échelle inconnue';
    texte.title = "Le fichier ne porte pas de résolution physique : "
      + "aucune mesure en micromètres n'est possible, donc aucune catégorie de "
      + "stadification ne peut être établie.";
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
    ? `${mesure}  ·  ×${nombre(etat.vue.echelle, 1)} au-delà du natif` : mesure;
  texte.title = audela
    ? "Grossissement supérieur a la résolution de numérisation. Aucun détail "
      + "supplémentaire n'existe dans le fichier : les blocs visibles sont des "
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
function suivreProgression(bouton, lame) {
  const minuterie = setInterval(async () => {
    try {
      const etape = await api('/api/progression');
      // Si l'operateur a change de lame entre-temps, le bouton appartient a une
      // autre lame : on n'y ecrit plus la progression de la precedente.
      if (!etape.active || etat.lame !== lame) return;
      const reste = etape.restant_s !== null && etape.restant_s !== undefined
        ? `, ${Math.ceil(etape.restant_s / 60)} min restantes` : '';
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
  const lameDemandee = etat.lame;
  bouton.disabled = true;
  bouton.textContent = 'Analyse en cours…';
  const arreter = suivreProgression(bouton, lameDemandee);
  $('barre-progression').hidden = false;
  try {
    const resultat = await api('/api/analyser', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      // L'impression part avec la demande : le journal prouve l'ordre de lecture.
      body: JSON.stringify({ lame: lameDemandee, impression: $('impression-prealable').value || null }),
    });
    /* L'operateur a pu ouvrir une autre lame pendant le calcul. Le serveur garde
       le resultat ; l'afficher ici collerait l'analyse d'une lame sur une autre,
       la faute la plus grave possible pour cet ecran. */
    if (etat.lame !== lameDemandee) return;
    etat.analyse = resultat;
    activerAssistance();
  } catch (erreur) {
    afficherAlertes([`Analyse impossible : ${erreur.message}`]);
    bouton.disabled = false;
  } finally {
    arreter();
    $('barre-progression').hidden = true;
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
   'bloc-incertitude', 'bloc-gradcam', 'bloc-similaires', 'bloc-copilote', 'bloc-decision'].forEach((id) => { $(id).hidden = false; });
  reinitialiserCopilote();

  const analyse = etat.analyse;
  const maximum = analyse.tuiles.reduce((m, t) => Math.max(m, t.p), 0);
  $('score-valeur').textContent = nombre(maximum, 4);
  peuplerConclusion(analyse.conclusion);

  $('m-tuiles').textContent = analyse.inference.tuiles;
  $('m-relire').textContent =
    `${analyse.inference.a_relire} (${Math.round(100 * analyse.inference.a_relire / analyse.inference.tuiles)} %)`;
  $('m-duree').textContent = `${analyse.inference.ms_par_tuile} ms`;
  $('m-coloration').textContent = analyse.coloration
    ? `Macenko, H:E ${nombre(analyse.coloration.ratio_he, 3)}` : 'non appliquée';

  const alertes = [...(analyse.tuilage.alertes || [])];
  if (etat.infos.topographie_reelle === false) {
    alertes.push("Dossier de tuiles : la disposition affichée ne restitue pas la "
      + "topographie réelle de la lame.");
  }
  afficherAlertes(alertes);

  peuplerRegions(analyse.regions);
  peuplerIncertitude(analyse);
  construireRelecture(analyse);
  // La liste de travail et le tableau des cas doivent savoir que la machine a
  // tourne, sans attendre un rechargement de la page.
  if (etat.lames[etat.index]) {
    etat.lames[etat.index].analysee = true;
    if (etat.lames[etat.index].statut !== 'signe') etat.lames[etat.index].statut = 'en_cours';
  }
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
         <span class="titre">Aucune région au-dessus du seuil</span>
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
    ? `${signalees.length} (${Math.round(100 * signalees.length / tuiles.length)} %)` : '0';

  /* Mediane et non moyenne : la distribution des ecarts-types est asymetrique, et une
     moyenne serait tiree par la poignee de tuiles les plus incertaines. */
  if (mesurees.length) {
    const tries = mesurees.map((t) => t.sigma).sort((a, b) => a - b);
    $('i-median').textContent = nombre(tries[Math.floor(tries.length / 2)], 4);
  } else {
    $('i-median').textContent = 'aucune';
  }

  const part = tuiles.length ? signalees.length / tuiles.length : 0;
  // « 50 % » avec une espace n'est pas une valeur CSS : la barre restait vide. On l'étire par transform,
  // la seule propriété que le navigateur anime sans recalculer la mise en page (12 nov. 2026).
  $('tri-part').style.transform = `scaleX(${part.toFixed(3)})`;

  /* On dit ce que le chiffre implique pour le praticien, pas seulement sa valeur.
     Et l'on nomme le cas ou le tri deborde : sur des donnees hors domaine, le seuil
     calibre sur le test verrouille se declenche partout : c'est une alarme utile,
     pas une panne, mais il faut le dire. */
  const horsDomaine = part > 0.3;
  $('tri-lecture').innerHTML = horsDomaine
    ? `<strong>${Math.round(part * 100)} %</strong> des tuiles sont signalées, bien `
      + `au-delà des 10 % attendus. Le seuil est calibré sur PatchCamelyon : un tel `
      + `débordement indique que cette lame s'écarte du domaine d'entraînement. `
      + `A interpréter comme une alerte de décalage, pas comme un tri exploitable.`
    : `Relire <strong>${signalees.length}</strong> tuile(s) sur ${tuiles.length} `
      + `couvre les cas où le modèle hésite le plus. Les tuiles hors de la bande `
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

/* Ce qui s'affiché en tete n'est pas une probabilite mais une TAILLE et une CATEGORIE.
   Les seuils de 0,2 mm et 2 mm decident du stade pN et de la conduite a tenir ; un
   score de 0,95 ne dit rien a un pathologiste. Convention relevee chez Paige, qui
   n'affiché aucune probabilité nulle part dans son panneau d'analyse. */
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

/* Un clic hors de toute tuile analysee doit repondre quelque chose : le silence se
   lit comme une panne. On le dit dans les panneaux, la ou le regard attend la
   reponse, et le message s'efface au premier clic utile. */
function expliquerVide() {
  $('gradcam-contenu').hidden = true;
  $('gradcam-vide').hidden = false;
  $('similaires-contenu').hidden = true;
  $('similaires-vide').hidden = false;
  for (const id of ['gradcam-vide', 'similaires-vide']) {
    const detail = $(id).querySelector('.detail');
    if (!detail.dataset.origine) detail.dataset.origine = detail.textContent;
    detail.textContent = 'Aucune tuile analysée à cet endroit : seules les zones ou '
      + 'du tissu a été retenu portent une explication.';
  }
}

function retablirVides() {
  for (const id of ['gradcam-vide', 'similaires-vide']) {
    const detail = $(id).querySelector('.detail');
    if (detail.dataset.origine) detail.textContent = detail.dataset.origine;
  }
}

$('gradcam-opacite').oninput = () => {
  $('gradcam-image').style.opacity = $('gradcam-opacite').value / 100;
};

/* Le Grad-CAM est demande a la tuile, pas calcule pour toute la lame : une passe
   arriere par tuile couterait cher pour une information que le praticien ne consulte
   que sur les quelques regions qui l'interrogent. */
async function expliquerTuile(xLame, yLame) {
  const tuile = tuilePlusProche(xLame, yLame);
  if (!tuile) { expliquerVide(); return; }

  retablirVides();
  $('gradcam-vide').hidden = true;
  $('gradcam-contenu').hidden = false;
  const requete = `${cheminLame(etat.lame)}?x=${tuile.x}&y=${tuile.y}&cote=${tuile.cote}`;
  $('gradcam-fond').src = `/api/region/${cheminLame(etat.lame)}`
    + `?x=${tuile.x}&y=${tuile.y}&largeur=${tuile.cote}&hauteur=${tuile.cote}&sortie=192`;
  $('gradcam-image').src = `/api/gradcam/${requete}`;
  $('gradcam-image').style.opacity = $('gradcam-opacite').value / 100;
  $('gradcam-tuile').textContent = `Tuile (${tuile.x}, ${tuile.y}), côté ${tuile.cote} px`
    + (tuile.mesuree ? ` · écart-type ${nombre(tuile.sigma, 4)}` : '');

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
      ? `Masquer les 20 % de pixels les plus regardés fait varier la probabilité de `
        + `${nombre(mesures.chute, 3)}, ${mesures.chute >= reperes.chute_mediane
            ? 'au-dessus' : 'en dessous'} de la médiane de `
        + `${nombre(reperes.chute_mediane, 3)} mesurée sur 250 patches positifs.`
      : `Le test contrefactuel ne s'interprète que sur une prediction positive : `
        + `ici la probabilité est de ${nombre(mesures.probabilite, 3)}.`;

    $('gradcam-lecture').innerHTML =
      `L'attention porte ${surCentre ? '<strong>sur</strong>' : '<strong>hors</strong>'} `
      + `de la région diagnostique centrale (repères mesures : `
      + `${nombre(reperes.ratio_centre_cancer, 2)} sur les cancers, `
      + `${nombre(reperes.ratio_centre_sain, 2)} sur les sains). `
      + lectureChute
      + ` Cette carte n'est pas un contour de lésion.`;
  } catch (erreur) {
    $('gradcam-lecture').textContent = `Mesures indisponibles : ${erreur.message}`;
  }
}

async function chercherSimilaires(xLame, yLame) {
  const tuile = tuilePlusProche(xLame, yLame);
  if (!tuile) { expliquerVide(); return; }

  $('similaires-vide').hidden = true;
  $('similaires-contenu').hidden = false;
  const liste = $('liste-similaires');
  liste.innerHTML = '<li class="note">Recherche...</li>';

  try {
    const url = `/api/similaires/${cheminLame(etat.lame)}`
      + `?x=${tuile.x}&y=${tuile.y}&cote=${tuile.cote}`;
    const donnees = await api(url);
    const resume = donnees.resume;

    $('similaires-entete').textContent =
      (donnees.moteur === 'faiss' ? 'Index FAISS' : `Recherche exacte (${donnees.moteur})`)
      + ` · ${donnees.base} tuiles de cette lame`;

    liste.innerHTML = '';
    donnees.voisins.forEach((voisin) => {
      const element = document.createElement('li');
      const vignette = `/api/region/${cheminLame(etat.lame)}`
        + `?x=${voisin.x}&y=${voisin.y}&largeur=${voisin.cote}`
        + `&hauteur=${voisin.cote}&sortie=96`;
      const part = Math.round(Math.max(0, Math.min(1, voisin.similarite)) * 100);
      element.innerHTML =
        `<img src="${vignette}" alt="">
         <span class="infos">
           <span class="ligne-sim"><span class="sim">${nombre(voisin.similarite, 3)}</span>
             <span class="jauge-sim"><span style="width:${part}%"></span></span></span>
           <span class="etiq ${voisin.etiquette === 'suspect' ? 'suspecte' : 'saine'}">${
             voisin.etiquette} · p ${nombre(voisin.probabilite, 3)}</span>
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
        + (isole ? `<strong>Cas isolé</strong> : le modèle ne le rapproche pas nettement `
                 + `d'un groupe. A regarder même si le score est confiant. `
                 : `Le modèle traite ce cas comme ses semblables. `)
        + `Ces étiquettes sont des predictions du modèle, pas des verdicts valides. `
        + `Repere mesure sur le test verrouillé : précision au rang 5 de 97,9 %.`
      : 'Aucun voisin dans la base de cette lame.';
  } catch (erreur) {
    liste.innerHTML = '';
    $('similaires-lecture').textContent = `Recherche indisponible : ${erreur.message}`;
  }
}

// ---------------------------------------------------------------- relecture guidee

/* La mesure d'incertitude devient un geste : les tuiles signalees defilent, les plus
   incertaines d'abord, chacune centree dans la vue avec son explication et ses cas
   comparables. C'est le protocole mesure sur le test verrouille : relire les 10 %
   les plus incertains capte 20,2 % des erreurs : transpose en action d'ecran. */
const relecture = { file: [], position: -1 };

function construireRelecture(analyse) {
  const signalees = (analyse.tuiles || []).filter((t) => t.relire);
  const mesurees = signalees.filter((t) => t.mesuree).sort((a, b) => b.sigma - a.sigma);
  const autres = signalees.filter((t) => !t.mesuree);
  relecture.file = [...mesurees, ...autres];
  relecture.position = -1;
  etat.tuileRelecture = null;
  $('parcours-relecture').hidden = true;
  $('parcours-demarrer').hidden = relecture.file.length === 0;
  if (relecture.file.length) {
    $('parcours-demarrer').textContent =
      `Relire les ${relecture.file.length} tuiles signalées`;
  }
}

function montrerRelecture(pas) {
  if (!relecture.file.length) return;
  relecture.position = Math.max(0, Math.min(relecture.file.length - 1,
                                            relecture.position + pas));
  const tuile = relecture.file[relecture.position];
  $('parcours-demarrer').hidden = true;
  $('parcours-relecture').hidden = false;
  $('parcours-position').textContent =
    `Tuile ${relecture.position + 1} / ${relecture.file.length}`;
  $('parcours-sigma').textContent = tuile.mesuree
    ? `ecart-type ${nombre(tuile.sigma, 4)} · p ${nombre(tuile.p, 3)}`
    : (tuile.motif || 'non mesurée');
  $('parcours-precedent').disabled = relecture.position === 0;
  $('parcours-suivant').disabled = relecture.position === relecture.file.length - 1;

  etat.tuileRelecture = tuile;
  /* On vise une fenetre de trois tuiles de cote, pas la tuile seule : allerVers
     zoomerait a 4x numerique sur 96 px, gros pixels sans information. La relecture
     demande la tuile ET son voisinage, a un grossissement encore honnete. */
  allerVers({ x: tuile.x - tuile.cote, y: tuile.y - tuile.cote,
              largeur: tuile.cote * 3, hauteur: tuile.cote * 3 });
  const cx = tuile.x + tuile.cote / 2;
  const cy = tuile.y + tuile.cote / 2;
  expliquerTuile(cx, cy);
  chercherSimilaires(cx, cy);
}

$('parcours-demarrer').onclick = () => montrerRelecture(1);
$('parcours-precedent').onclick = () => montrerRelecture(-1);
$('parcours-suivant').onclick = () => montrerRelecture(1);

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
      etat.analyse.decision = { id: reponse.decision_id, issue: reponse.issue };
      $('etat-decision').textContent =
        `Decision #${reponse.decision_id} : ${reponse.issue}, enregistrée au journal.`;
      $('compte-rendu-statut').textContent = 'décision signee, prêt à exporter';
      $('compte-rendu-statut').classList.add('pret');
      etat.lames[etat.index].analysee = true;
      etat.lames[etat.index].statut = 'signe';
      peuplerListeLames();
      [...$('liste-lames').children][etat.index]?.classList.add('active');
    } catch (erreur) {
      $('etat-decision').textContent = `Échec de l'enregistrement : ${erreur.message}`;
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
   Sans cela, un clic sur une lame tournee designerait une tuile decalee, et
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
   Elles sont affichees AVANT toute analyse : une limite lue apres coup n'a rien servi. */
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

/* « Pop-out slide label » chez Paige : l'étiquette reste visible pendant qu'on
   navigue dans le tissu. Le pathologiste verifie l'identite sans perdre sa place. */
$('bouton-detacher').onclick = () => {
  const source = `/api/associee/${cheminLame(etat.lame)}`
    + `?cle=${encodeURIComponent(etat.etiquetteCle || 'label')}`;
  const fenetre = window.open('', 'etiquette', 'width=420,height=340');
  if (!fenetre) return;
  fenetre.document.title = `Étiquette · ${etat.lame}`;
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
    const calcul = verdict.calcul || {};
    const enCours = calcul.etat === 'en_attente' || calcul.etat === 'en_cours';
    $('verdict-raison').textContent = enCours
      ? (calcul.etat === 'en_attente'
        ? "Lame en file de calcul : le verdict s'affichera seul."
        : `Calcul des représentations : ${calcul.faites || 0} tuiles sur ${calcul.total || '…'}`
          + (calcul.total ? ` (${Math.round(100 * (calcul.faites || 0) / calcul.total)} %)` : ''))
      : verdict.raison;
    $('verdict-repli').textContent = verdict.repli || '';
    /* La lame est calculee en arriere-plan : on redemande le verdict toutes les 5 s, tant que la
       meme lame est ouverte, puis il apparait sans que le pathologiste ait rien fait. */
    clearTimeout(etat.minuterieVerdict);
    if (enCours) {
      const lame = etat.lame;
      etat.minuterieVerdict = setTimeout(() => { if (etat.lame === lame) chargerVerdict(); }, 5000);
    }
    return;
  }

  const perf = verdict.performances || {};
  $('verdict-probabilite').textContent =
    `${nombre(100 * verdict.probabilite, 1)} %, ${verdict.positive ? 'positive' : 'negative'}`;
  $('verdict-probabilite').className =
    `verdict-valeur ${verdict.positive ? 'positive' : 'negative'}`;
  $('verdict-methode').textContent =
    `${verdict.methode}, sur ${verdict.tuiles} tuiles`
    + (verdict.echantillonne ? ' (sac échantillonné)' : '');
  const externe = perf.auc_externe;
  $('verdict-performance').textContent = perf.auc_ensemble
    ? `AUC ${nombre(perf.auc_ensemble, 4)} sur ${perf.lames_test} lames de test de ${perf.jeu}`
      + (externe ? ` ; ${nombre(externe.auc, 3)} [${nombre(externe.ic95[0], 3)} ; ${nombre(externe.ic95[1], 3)}]`
        + ` sur ${externe.lames} lames d'un autre hôpital (${externe.jeu}), sans réentraînement.` : '.')
    : perf.auc_validation_croisee
      ? `AUC ${nombre(perf.auc_validation_croisee, 4)} ± ${nombre(perf.ecart_type, 4)}`
        + ` sur ${perf.lames_test} lames de ${perf.jeu}, validation croisee 5 plis.`
      : '';

  /* Un verdict de lame sans les tuiles qui l'ont porte demande au pathologiste de
     croire un nombre. L'attention est la seule justification verifiable. */
  $('verdict-decisives').innerHTML = (verdict.decisives || []).map((entree, i) => `
    <li><span class="rang">${entree.rang}</span>
        ${entree.x === undefined ? `<span class="tuile">tuile ${entree.tuile}</span>`
          : `<button type="button" class="tuile lien" data-decisive="${i}" title="Centrer la vue sur cette tuile">tuile ${entree.tuile}</button>`}
        <span class="poids">${nombre(100 * entree.poids, 2)} %</span></li>`).join('');
  /* Avec les coordonnees (representations .pt), chaque tuile decisive se retrouve sur la lame. */
  $('verdict-decisives').querySelectorAll('[data-decisive]').forEach((bouton) => {
    const entree = verdict.decisives[Number(bouton.dataset.decisive)];
    bouton.onclick = () => executerActionCopilote({ type: 'centrer', x: entree.x, y: entree.y, cote: entree.cote });
  });
}

$('bouton-compte-rendu').onclick = () => {
  if (!etat.analyse) {
    afficherAlertes(['Aucune analyse à exporter pour cette lame.']);
    return;
  }
  // Le compte rendu mis en page s'ouvre dans un onglet : « Enregistrer en PDF » y produit le fichier sur le
  // poste, et le texte brut reste téléchargeable depuis la même page (12 nov. 2026).
  window.open(`/compte-rendu/${cheminLame(etat.lame)}`, '_blank', 'noopener');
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

/* Lecture du code de l'étiquette. Le but n'est pas cosmetique : c'est de detecter
   qu'on a ouvert la lame d'une autre patiente. La concordance est SIGNALEE, jamais
   tranchee : une alerte souvent fausse finit par etre ignoree. */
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
    ? `Code lu : ${lecture.contenu}, concorde avec ${lecture.attendu}.`
    : `Code lu : ${lecture.contenu}, NE CONCORDE PAS avec ${lecture.attendu}. A verifier.`;
  ligne.classList.toggle('avertissement', !lecture.concorde);
  ligne.hidden = false;
}

// ---------------------------------------------------------------- vues

/* Deux vues de premier niveau : la liste des cas et la lame ouverte. La liste est
   l'écran de travail réel d'un pathologiste ; la visionneuse est ce dans quoi il
   entre pour un cas donne. */
function montrerVue(nom) {
  etat.vue2 = nom;
  $('vue-reglages').hidden = nom !== 'reglages';
  if (nom === 'reglages') { chargerProfil(); chargerMoteurs().catch(() => {}); }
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
  a_lire: { signe: '○', titre: "Aucune lame analysée par le modèle" },
  en_cours: { signe: '◐', titre: "Une partie des lames analysée par le modèle" },
  signe: { signe: '●', titre: "Toutes les lames analysées par le modèle" },
};

/* La colonne IA dit si la MACHINE a tourne, lame par lame ; la colonne Statut dit
   ou en est le MEDECIN. Les deux etaient calculees depuis la meme source, ce qui
   en faisait un doublon. */
function marqueIA(dossier) {
  const total = dossier.feuilles.length;
  const analysees = dossier.feuilles.filter((f) => f.analysee).length;
  const cle = analysees === 0 ? 'a_lire' : analysees < total ? 'en_cours' : 'signe';
  return { cle, titre: `${MARQUES_IA[cle].titre} (${analysees}/${total})`,
           signe: MARQUES_IA[cle].signe };
}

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

  const LIBELLES_STATUT = { a_lire: 'À lire', en_cours: 'En cours', signe: 'Validée' };
  const corps = $('tableau-cas').querySelector('tbody');
  corps.innerHTML = lignes.map((c) => `
    <tr data-cas="${c.identifiant}">
      <td class="colonne-ia ${marqueIA(c).cle}" title="${marqueIA(c).titre}"
        >${marqueIA(c).signe}</td>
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
    `Prélèvements : ${groupes.size}   ·   Lames : ${dossier.lames}`;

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
  $('p-dossier-surveille').value = profil.dossier_surveille || '';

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

// ---------------------------------------------------------------- moteurs

/* L'operateur doit voir quel modele juge ses lames et dans quel mode, sans le
   deduire : chaque ligne vient d'un fait constate par le serveur sur ce poste. */
const LIBELLES_MODE = {
  desactivee: 'désactivée',
  representations: 'représentations déposées',
  distant: 'serveur distant, non connecté',
};

function point(ok) {
  return `<span class="point ${ok ? 'ok' : 'non'}"></span>`;
}

function lignes(details) {
  return details.map(([cle, valeur]) => `<dt>${cle}</dt><dd>${valeur}</dd>`).join('');
}

async function chargerMoteurs() {
  const moteurs = await api('/api/moteurs');
  const f = moteurs.fragment;
  const l = moteurs.lame_entiere;
  const c = moteurs.coloration;

  $('fragment-etat').textContent = f.charge ? 'chargé · CPU local' : 'absent';
  $('fragment-etat').className = 'moteur-etat ' + (f.charge ? 'ok' : 'non');
  $('fragment-details').innerHTML = lignes([
    ['Modèle', f.nom],
    ['Empreinte', f.empreinte || '…'],
    ['Paramètres', f.parametres ? f.parametres.toLocaleString('fr') : '…'],
    ['Conformité', f.conforme ? `${point(true)} conforme aux valeurs publiées` : `${point(false)} écart`],
    ['Exécution', `${f.execution}${f.fils ? `, ${f.fils} fils` : ''}`],
    ['Dernier coût mesuré', f.ms_par_tuile ? `${f.ms_par_tuile} ms par tuile` : 'aucune analyse dans cette session'],
    ['Protocole', f.protocole],
    ['Licence', f.licence],
  ]);

  $('lame-etat').textContent = LIBELLES_MODE[l.mode] || l.mode;
  $('lame-etat').className = 'moteur-etat '
    + (l.mode === 'desactivee' ? 'neutre' : l.mode === 'representations' ? 'ok' : 'attention');
  const encodeur = l.encodeur_local || {};
  $('lame-details').innerHTML = lignes([
    ['Modèle', l.nom],
    ['Agrégateur ABMIL', l.abmil_checkpoint
      ? `${point(true)} présent, ${l.abmil_checkpoint.split('/').pop()}`
      : `${point(false)} introuvable sur ce poste`],
    ['Représentations déposées', `${point(l.representations_disponibles > 0)} ${l.representations_disponibles} lame(s)`],
    ['H-optimus-0 sur ce poste', `${point(encodeur.timm)} timm · ${point(encodeur.jeton_hf)} jeton HF · ${point(encodeur.poids_en_cache)} poids en cache`],
    ['Licence', l.licence],
    ['Limite', l.note],
  ]);
  const choix = document.querySelector(`input[name="mode-lame"][value="${l.mode}"]`);
  if (choix) choix.checked = true;
  $('serveur-representations').value = l.serveur_representations || '';
  $('champ-serveur').hidden = l.mode !== 'distant';

  $('coloration-details').innerHTML = lignes([
    ['Méthode', c.methode],
    ['Référence du site', c.reference_site ? 'matrice du site enregistrée' : 'aucune : estimée lame par lame'],
    ['Dernière analyse', c.derniere
      ? `${c.derniere.methode || 'Macenko'}, ratio H:E ${nombre(c.derniere.ratio_he, 3)}, ${c.derniere.estimee_sur}`
      : 'aucune analyse dans cette session'],
  ]);
  majPastilleLameEntiere(l);
  chargerSurveillance().catch(() => {});
  // Au point d'usage aussi : avant d'activer, l'operateur lit quel moteur va juger.
  const ligne = $('activation-moteurs');
  if (ligne) {
    ligne.textContent = `Lecture fragment : ${f.nom.split(' +')[0]}, CPU local`
      + ` · Lecture lame entière : ${LIBELLES_MODE[l.mode] || l.mode}`
      + (l.mode === 'desactivee' ? ' (Réglages, Modèles et moteurs)' : '');
  }
}

const LIBELLES_MECANISME = {
  evenements: 'événements du système de fichiers',
  balayage: 'balayage à la demande',
  aucun: 'aucun',
};

async function chargerSurveillance() {
  const s = await api('/api/surveillance');
  const pastille = $('arrivee-etat');
  if (s.erreur) {
    pastille.textContent = 'dossier introuvable';
    pastille.className = 'moteur-etat non';
  } else if (s.active) {
    pastille.textContent = `active · ${s.mecanisme === 'evenements' ? 'événements' : 'balayage'}`;
    pastille.className = 'moteur-etat ok';
  } else {
    pastille.textContent = 'inactive';
    pastille.className = 'moteur-etat neutre';
  }
  const arrivees = s.arrivees || [];
  const derniere = arrivees[arrivees.length - 1];
  const octets = (n) => n >= 1e9 ? `${(n / 1e9).toFixed(2).replace('.', ',')} Go`
    : n >= 1e6 ? `${Math.round(n / 1e6)} Mo` : `${Math.round(n / 1e3)} ko`;
  $('arrivee-details').innerHTML = lignes([
    ['Dossier de travail', s.dossier || '…'],
    ['Origine', s.dossier_surveille_profil ? 'profil du laboratoire' : 'ligne de commande'],
    ['Mécanisme', LIBELLES_MECANISME[s.mecanisme] || s.mecanisme],
    ['Lames présentes au démarrage', s.lames_connues_au_demarrage ?? '…'],
    ['Arrivées depuis', `${s.pretes || 0} prête(s)`
      + (s.en_cours_ecriture ? `, ${s.en_cours_ecriture} en cours d'écriture` : '')],
    ['Dernière arrivée', derniere
      ? `${derniere.lame}, ${octets(derniere.octets)}, ${derniere.prete ? 'prête' : 'en cours d\'écriture'}`
      : 'aucune dans cette session'],
  ]);
}

function majPastilleLameEntiere(l) {
  const pastille = $('etat-lame-entiere');
  pastille.textContent = `lame entière : ${LIBELLES_MODE[l.mode] || l.mode}`;
  pastille.className = 'pastille ' + (l.mode === 'representations' ? 'conforme' : 'neutre');
  pastille.title = l.mode === 'desactivee'
    ? 'Branche H-optimus-0 + ABMIL désactivée : se configure dans Réglages, Modèles et moteurs'
    : `Branche H-optimus-0 + ABMIL : ${LIBELLES_MODE[l.mode]}`;
}

document.querySelectorAll('input[name="mode-lame"]').forEach((radio) => {
  radio.onchange = () => {
    $('champ-serveur').hidden = radio.value !== 'distant';
    $('moteurs-message').textContent = '';
  };
});

$('form-moteurs').onsubmit = async (evenement) => {
  evenement.preventDefault();
  const mode = document.querySelector('input[name="mode-lame"]:checked');
  try {
    await api('/api/moteurs', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        mode_lame_entiere: mode ? mode.value : 'desactivee',
        serveur_representations: $('serveur-representations').value,
      }),
    });
    $('moteurs-message').textContent = 'Moteurs enregistrés pour cet établissement.';
    $('moteurs-message').className = 'note';
    await chargerMoteurs();
    if (etat.assistanceActive) chargerVerdict();
  } catch (erreur) {
    $('moteurs-message').textContent = erreur.message;
    $('moteurs-message').className = 'note avertissement';
  }
};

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
        dossier_surveille: $('p-dossier-surveille').value.trim(),
        calibrable,
      }),
    });
    $('profil-message').textContent =
      `Profil enregistré. Nouvelle empreinte : ${profil.empreinte}. `
      + "Elle figurera dans les comptes rendus produits désormais.";
    $('profil-message').className = 'note';
    chargerProfil();
    // Le dossier de travail a pu changer : la liste et la surveillance suivent.
    chargerMoteurs().catch(() => {});
    arriveesConnues = null;
    chargerListeLames().then(peuplerListeLames).catch(() => {});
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
const ONGLETS = {"resultat": ["bloc-score", "bloc-confiance", "bloc-verdict", "bloc-regions"], "explication": ["bloc-affichage", "bloc-incertitude", "bloc-gradcam", "bloc-similaires"], "questions": ["bloc-copilote"], "decision": ["bloc-decision", "bloc-limites"]};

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

// ---------------------------------------------------------------- copilote

/* Le copilote repond sur l'analyse ouverte, a partir de faits numerotes du journal et
   des referentiels. Tout texte venu du serveur passe par echapper() avant d'entrer dans
   la page : la reponse d'un modele de langage est une entree non fiable. */
const echapper = (texte) => String(texte ?? '').replace(/[&<>"']/g, (c) =>
  ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const MOTEURS_COPILOTE = { site: 'Modèle local', cloud: 'Modèle hébergé (HDS)', extractif: 'Sans modèle',
                           mistral: 'Questions générales : Mistral (UE)', bedrock: 'Questions générales : Claude (UE)',
                           silence: 'Pas de réponse sourcée' };
let modelesCopilote = {};
let numeroReponse = 0;

async function reinitialiserCopilote() {
  $('copilote-fil').innerHTML = '';
  $('copilote-exemples').hidden = false;
  const etatCopilote = $('copilote-etat');
  const ecrire = (classe, texte) => {
    etatCopilote.className = `copilote-etat ${classe}`;
    etatCopilote.lastElementChild.textContent = texte;
  };
  try {
    const sante = await api('/api/copilote/sante');
    modelesCopilote = sante.modeles || {};
    const externes = Object.keys(sante.serveurs_joignables);
    const pret = externes.find((mode) => sante.serveurs_joignables[mode]);
    // Un mode absent de la table s'affiche sous son nom technique, jamais « undefined » (vu le 12 nov. 2026).
    if (pret) ecrire('ok', `${MOTEURS_COPILOTE[pret] || pret} prêt · ${modelesCopilote[pret] || ''}`);
    else if (externes.length) ecrire('attention', 'Modèle injoignable : réponses sans modèle');
    else ecrire('', 'Sans modèle, par choix de l’établissement');
  } catch (erreur) {
    ecrire('ko', 'Copilote indisponible sur ce poste');
  }
}

function texteCite(texte, prefixe) {
  return echapper(texte)
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    // [A12.T] ou [A80.P1, A80.P2] : une pastille par fait cite.
    .replace(/\s*\[([A-Z][A-Z0-9.]*(?:\s*[,;]\s*[A-Z][A-Z0-9.]*)*)\]/g, (_, groupe) => groupe.split(/\s*[,;]\s*/)
      .map((id) => `<button type="button" class="cite" data-cible="${prefixe}${id}" title="Voir la source">${id}</button>`)
      .join(''));
}

/* Quand le modele n'a pas repondu, on dit pourquoi : injoignable, ou reponse refusee
   par le validateur, avec le texte refuse. Sans cette trace, le repli sur le moteur
   sans modele ressemble a une panne. */
function pourquoiSansModele(reponse) {
  const essais = reponse.tentatives.filter((t) => t.mode !== 'extractif');
  if (!essais.length || reponse.moteur === 'site' || reponse.moteur === 'cloud') return '';
  const lignes = essais.map((t) => {
    const nom = MOTEURS_COPILOTE[t.mode] + (t.modele ? ` (${t.modele})` : '');
    if (t.erreur) return `<li>${echapper(nom)} : injoignable ou trop lent (${t.secondes} s).</li>`;
    return `<li>${echapper(nom)} a répondu en ${t.secondes} s, réponse refusée : ${echapper((t.motifs || []).join(' ; '))}`
      + `<pre>${echapper(t.reponse_brute)}</pre></li>`;
  }).join('');
  return `<details class="copilote-pourquoi"><summary>Pourquoi sans modèle ?</summary><ul>${lignes}</ul></details>`;
}

function carteCopilote(reponse) {
  const prefixe = `c${++numeroReponse}-`;
  const classe = ['site', 'cloud'].includes(reponse.moteur) ? 'modele'
    : (reponse.moteur === 'extractif' ? 'secours' : 'silence');
  const nom = MOTEURS_COPILOTE[reponse.moteur] + (modelesCopilote[reponse.moteur] ? ` · ${modelesCopilote[reponse.moteur]}` : '');
  const sources = reponse.faits_cites.map((f) =>
    `<li id="${prefixe}${echapper(f.id)}"><span class="id">${echapper(f.id)}</span>`
    + `<span>${echapper(f.texte)}${f.source ? `<em>${echapper(f.source)}</em>` : ''}</span></li>`).join('');
  return `<div class="copilote-entete"><span class="copilote-moteur ${classe}">${echapper(nom)}</span>`
    + `<span>${nombre(reponse.secondes, 1)} s</span>`
    // La competence metier retenue est affichee : on sait sur quelle fiche le modele a repondu.
    + (reponse.competences?.length ? `<span title="Compétences métier appliquées">${echapper(reponse.competences.join(', '))}</span>` : '')
    + '</div>'
    + `<p class="copilote-texte">${texteCite(reponse.reponse, prefixe)}</p>`
    // Sans impression ni decision journalisees (analyse ancienne ou lancee hors de cet
    // ecran), la fiche ne contient pas les resultats : un silence peut venir de la.
    + (reponse.silence && !etat.analyse?.impression && !etat.analyse?.decision
      ? '<p class="note">Les résultats de l’algorithme ne sont commentés qu’après votre décision, dans l’onglet Décision.</p>' : '')
    + pourquoiSansModele(reponse)
    + (sources ? `<ul class="copilote-sources">${sources}</ul>` : '')
    // Gestes proposes par le copilote : executes par la visionneuse, jamais par le modele.
    + ((reponse.actions || []).length ? `<div class="copilote-actions" data-actions="${echapper(JSON.stringify(reponse.actions))}">${reponse.actions.map((a, i) =>
      `<button type="button" class="action" data-action="${i}">${echapper(a.libelle)}</button>`).join('')}</div>` : '')
    // Retour du pathologiste, seulement quand une trace existe pour le recevoir (Langfuse, demonstration).
    + (reponse.trace_id ? `<div class="copilote-retour" data-trace="${echapper(reponse.trace_id)}"><span>Cette réponse vous a-t-elle servi ?</span>`
      + '<button type="button" class="utile" data-utile="1">Oui</button><button type="button" class="utile" data-utile="0">Non</button></div>' : '');
}

async function questionnerCopilote(question) {
  question = question.trim();
  if (!question || !etat.analyse) return;
  $('copilote-exemples').hidden = true;
  const fil = $('copilote-fil');
  const bulle = document.createElement('p');
  bulle.className = 'copilote-question';
  bulle.textContent = question;
  const carte = document.createElement('div');
  carte.className = 'copilote-carte';
  carte.innerHTML = '<p class="copilote-attente">Recherche des faits, puis rédaction…</p>';
  fil.append(bulle, carte);
  carte.scrollIntoView({ block: 'nearest' });
  const debut = Date.now();
  const minuterie = setInterval(() => {
    carte.firstElementChild.textContent = `Rédaction en cours · ${Math.round((Date.now() - debut) / 1000)} s`;
  }, 1000);
  $('copilote-envoyer').disabled = true;
  $('copilote-question').value = '';
  const analyseDemandee = etat.analyse.analyse_id;
  try {
    const reponse = await api('/api/copilote', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, analyse_id: analyseDemandee }),
    });
    // Une reponse qui arrive apres un changement de lame ne s'affiche pas sur l'autre.
    if (etat.analyse?.analyse_id !== analyseDemandee) return;
    carte.innerHTML = carteCopilote(reponse);
  } catch (erreur) {
    carte.innerHTML = `<p class="copilote-erreur">${echapper(erreur.message)}</p>`;
  } finally {
    clearInterval(minuterie);
    $('copilote-envoyer').disabled = false;
  }
}

$('copilote-formulaire').addEventListener('submit', (evenement) => {
  evenement.preventDefault();
  questionnerCopilote($('copilote-question').value);
});
$('copilote-question').addEventListener('keydown', (evenement) => {
  // Entree envoie, Maj+Entree passe a la ligne.
  if (evenement.key === 'Enter' && !evenement.shiftKey) {
    evenement.preventDefault();
    if (!$('copilote-envoyer').disabled) questionnerCopilote($('copilote-question').value);
  }
});
$('copilote-exemples').addEventListener('click', (evenement) => {
  const bouton = evenement.target.closest('button');
  if (bouton) questionnerCopilote(bouton.textContent);
});
/* Un geste propose par le copilote est execute par la visionneuse elle-meme, avec ses propres
   fonctions : centrer sur une tuile, ouvrir la relecture, exporter le compte rendu. Le modele
   n'a jamais la main sur l'ecran, il ne fait que proposer. */
function executerActionCopilote(action) {
  if (action.type === 'centrer' && etat.analyse) {
    allerVers({ x: action.x - action.cote, y: action.y - action.cote, largeur: action.cote * 3, hauteur: action.cote * 3 });
    expliquerTuile(action.x + action.cote / 2, action.y + action.cote / 2);
  } else if (action.type === 'relecture') {
    montrerOnglet('explication');
    montrerRelecture(1);
  } else if (action.type === 'compte_rendu') {
    montrerOnglet('decision');
    $('bouton-compte-rendu').click();
  }
}

$('copilote-fil').addEventListener('click', async (evenement) => {
  const geste = evenement.target.closest('.action');
  if (geste) {
    const actions = JSON.parse(geste.closest('.copilote-actions').dataset.actions);
    executerActionCopilote(actions[Number(geste.dataset.action)]);
    return;
  }
  const retour = evenement.target.closest('.utile');
  if (retour) {
    // Le retour part au copilote, qui le pose sur la trace de la reponse. Un « non » demande un mot d'explication.
    const bloc = retour.closest('.copilote-retour');
    const utile = retour.dataset.utile === '1';
    const commentaire = utile ? null : (window.prompt("Qu'est-ce qui manquait ou était faux ? (facultatif)") || null);
    try {
      await api('/api/copilote/retour', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ trace_id: bloc.dataset.trace, utile, commentaire }) });
      bloc.textContent = 'Merci, retour enregistré.';
    } catch (erreur) {
      bloc.textContent = `Retour non enregistré : ${erreur.message}`;
    }
    return;
  }
  const bouton = evenement.target.closest('.cite');
  const cible = bouton && document.getElementById(bouton.dataset.cible);
  if (!cible) return;
  cible.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  cible.classList.add('eclaire');
  setTimeout(() => cible.classList.remove('eclaire'), 1400);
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
    const mesure = marque.mesure_um ? ` · ${Math.round(marque.mesure_um)} µm` : '';
    return `<li data-id="${marque.id}">
      <span class="annot-type">${marque.libelle_type}${mesure}</span>
      ${marque.texte ? `<span class="annot-texte">${marque.texte}</span>` : ''}
      <span class="annot-signature">${marque.auteur} · ${quand}</span>
      <button class="annot-retirer" title="Retirer (la trace est conservée)">×</button>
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
      sortie.textContent = `${Math.round(pixels)} px, échelle inconnue`;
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
      // Un clic manuel reprend la main sur le parcours guide : l'anneau suit le doigt.
      etat.tuileRelecture = null;
      expliquerTuile(lx, ly);
      chercherSimilaires(lx, ly);
      rendre();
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
  // Ctrl+O : ouvrir une lame depuis un disque, comme dans toute visionneuse.
  if ((evenement.ctrlKey || evenement.metaKey) && evenement.key.toLowerCase() === 'o') {
    evenement.preventDefault();
    ouvrirDialogue();
    return;
  }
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
  } else if (evenement.key === 'b' || evenement.key === 'B') {
    basculerListe();
  }
});

// Repli de la liste de travail : l'image repasse au-dessus du plancher de 74 %
// observe chez QuPath, ASAP et HistomicsUI. Le canvas se redimensionne par
// l'ecouteur de resize existant, pour ne pas dupliquer cette logique.
function basculerListe() {
  const replie = document.body.classList.toggle('liste-repliee');
  const bouton = $('replier-liste');
  if (bouton) {
    bouton.setAttribute('aria-pressed', String(replie));
    bouton.innerHTML = replie ? '&#10217;' : '&#10216;';
    bouton.title = (replie ? 'Deployer' : 'Replier') + ' la liste de travail (B)';
  }
  window.dispatchEvent(new Event('resize'));
}
if ($('replier-liste')) $('replier-liste').onclick = basculerListe;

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
       Démarrage impossible : ${erreur.message}</div>`);
});

// ---------------------------------------------------------------- ouvrir une lame

/* Le scanner depose ses lames dans le dossier surveille ; un praticien qui apporte
   une lame sur un disque, un partage ou une cle doit pouvoir l'ouvrir sans la copier.
   Le navigateur ne connait pas les chemins de la machine : le serveur, qui tourne sur
   ce poste, parcourt ses disques a sa place. */
const ouverture = { chemin: '', choisie: null };

const ICONES_ENTREE = {
  lecteur: '<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="2" y="4" width="12" height="8" rx="1.5" fill="none" stroke="currentColor" stroke-width="1.3"/><circle cx="11.5" cy="8" r="1" fill="currentColor"/></svg>',
  dossier: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M1.5 3.5A1.5 1.5 0 0 1 3 2h3.2l1.6 1.6H13a1.5 1.5 0 0 1 1.5 1.5v7A1.5 1.5 0 0 1 13 13.6H3a1.5 1.5 0 0 1-1.5-1.5v-8.6Z" fill="none" stroke="currentColor" stroke-width="1.3"/></svg>',
  lame: '<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="1.5" y="4" width="13" height="8" rx="1" fill="none" stroke="currentColor" stroke-width="1.3"/><rect x="3.5" y="6" width="3" height="4" fill="currentColor" opacity=".55"/></svg>',
  serie_dicom: '<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="1.5" y="3" width="10" height="7" rx="1" fill="none" stroke="currentColor" stroke-width="1.3"/><rect x="4.5" y="6" width="10" height="7" rx="1" fill="#FFFFFF" stroke="currentColor" stroke-width="1.3"/></svg>',
};
const LIBELLES_ENTREE = { lecteur: 'disque', dossier: 'dossier', lame: 'lame', serie_dicom: 'série DICOM' };

function octetsLisibles(n) {
  if (n === null || n === undefined) return '';
  if (n >= 1e9) return `${(n / 1e9).toFixed(1).replace('.', ',')} Go`;
  if (n >= 1e6) return `${Math.round(n / 1e6)} Mo`;
  return `${Math.max(1, Math.round(n / 1e3))} ko`;
}

function choisirEntree(ligne, entree) {
  [...$('ouvrir-entrees').children].forEach((autre) => autre.classList.remove('choisie'));
  ligne.classList.add('choisie');
  ouverture.choisie = entree.chemin;
  $('ouvrir-valider').disabled = false;
  $('ouvrir-saisie').value = entree.chemin;
}

async function naviguer(chemin) {
  $('ouvrir-message').textContent = '';
  $('ouvrir-message').className = 'note';
  const contenu = await api(`/api/parcourir?chemin=${encodeURIComponent(chemin || '')}`);
  ouverture.chemin = contenu.chemin;
  ouverture.choisie = null;
  $('ouvrir-valider').disabled = true;
  $('ouvrir-saisie').value = contenu.chemin;
  try { localStorage.setItem('pathos.dernierDossier', contenu.chemin); } catch (erreur) { /* prive */ }

  const fil = $('ouvrir-chemin');
  fil.innerHTML = '';
  const racine = document.createElement('button');
  racine.type = 'button';
  racine.textContent = 'Ce poste';
  racine.onclick = () => naviguer('');
  fil.appendChild(racine);
  contenu.segments.forEach((segment, i) => {
    const separateur = document.createElement('span');
    separateur.textContent = '›';
    fil.appendChild(separateur);
    const bouton = document.createElement('button');
    bouton.type = 'button';
    bouton.textContent = segment.nom;
    if (i === contenu.segments.length - 1) bouton.className = 'courant';
    bouton.onclick = () => naviguer(segment.chemin);
    fil.appendChild(bouton);
  });

  const liste = $('ouvrir-entrees');
  liste.innerHTML = '';
  if (!contenu.entrees.length) {
    liste.innerHTML = '<li class="vide">Aucune lame ni dossier ici.</li>';
  }
  let designee = null;
  contenu.entrees.forEach((entree) => {
    const ligne = document.createElement('li');
    ligne.className = entree.type + (entree.raccourci ? ' raccourci' : '');
    const meta = entree.type === 'lame' || entree.type === 'serie_dicom'
      ? [entree.fabricant, octetsLisibles(entree.octets)].filter(Boolean).join(' · ')
      : (entree.raccourci ? 'raccourci' : LIBELLES_ENTREE[entree.type]);
    ligne.innerHTML = `${ICONES_ENTREE[entree.type]}<span class="entree-nom">${entree.nom}</span>`
      + `<span class="entree-meta">${meta}</span>`;
    ligne.title = entree.chemin;
    if (entree.type === 'dossier' || entree.type === 'lecteur') {
      ligne.onclick = () => naviguer(entree.chemin).catch(signalerNavigation);
    } else {
      ligne.onclick = () => choisirEntree(ligne, entree);
      ligne.ondblclick = () => { choisirEntree(ligne, entree); validerOuverture(); };
      if (contenu.lame && contenu.lame.chemin === entree.chemin) designee = [ligne, entree];
    }
    liste.appendChild(ligne);
  });
  if (designee) {
    choisirEntree(...designee);
    designee[0].scrollIntoView({ block: 'nearest' });
  }

  const recentes = $('ouvrir-recents');
  const ul = recentes.querySelector('ul');
  ul.innerHTML = '';
  (contenu.recents || []).forEach((recente) => {
    const ligne = document.createElement('li');
    ligne.innerHTML = `<span class="entree-nom">${recente.nom}</span>`
      + `<span class="entree-meta">${recente.chemin}</span>`;
    ligne.title = recente.chemin;
    ligne.onclick = () => validerOuverture(recente.chemin);
    ul.appendChild(ligne);
  });
  recentes.hidden = !(contenu.recents || []).length;
}

function signalerNavigation(erreur) {
  $('ouvrir-message').textContent = erreur.message;
  $('ouvrir-message').className = 'note avertissement';
}

async function validerOuverture(chemin) {
  const cible = chemin || ouverture.choisie;
  if (!cible) return;
  const bouton = $('ouvrir-valider');
  bouton.disabled = true;
  bouton.textContent = 'Ouverture…';
  try {
    const nouvelle = await api('/api/ouvrir', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ chemin: cible }),
    });
    $('dialogue-ouvrir').close();
    await chargerListeLames();
    peuplerListeLames();
    const position = etat.lames.findIndex((feuille) => feuille.nom === nouvelle.identifiant);
    montrerVue('lame');
    if (position >= 0) ouvrirLame(position);
  } catch (erreur) {
    // Le lecteur a refuse la lame : le motif se lit ici, avant qu'elle n'entre en liste.
    signalerNavigation(erreur);
  } finally {
    bouton.textContent = 'Ouvrir la lame';
    bouton.disabled = !ouverture.choisie;
  }
}

function ouvrirDialogue() {
  if (!$('accueil').hidden) return;      // pas avant la declaration du praticien
  const dialogue = $('dialogue-ouvrir');
  if (dialogue.open) return;
  dialogue.showModal();
  let depart = '';
  try { depart = localStorage.getItem('pathos.dernierDossier') || ''; } catch (erreur) { /* prive */ }
  naviguer(depart).catch(() => naviguer('').catch(signalerNavigation));
}

$('bouton-ouvrir').onclick = ouvrirDialogue;
$('ouvrir-annuler').onclick = () => $('dialogue-ouvrir').close();
$('ouvrir-valider').onclick = () => validerOuverture();
$('ouvrir-formulaire').onsubmit = (evenement) => {
  evenement.preventDefault();
  const saisie = $('ouvrir-saisie').value.trim();
  if (!saisie) return;
  naviguer(saisie).catch(signalerNavigation);
};

/* Infobulles de la barre d'outils, d'après Emil Kowalski (skill emil-design-eng, 12 nov. 2026) : la première
   attend un instant pour ne pas clignoter au passage de la souris, les voisines s'ouvrent aussitôt tant que le
   pointeur reste dans la barre. La classe « instant » coupe la transition (style.css, section Finition). */
(() => {
  const barre = $('outils-vue');
  if (!barre) return;
  let minuteur = null;
  barre.addEventListener('pointerover', (evenement) => {
    if (!evenement.target.closest('button') || barre.classList.contains('instant')) return;
    clearTimeout(minuteur);
    minuteur = setTimeout(() => barre.classList.add('instant'), 450);
  });
  barre.addEventListener('pointerleave', () => {
    clearTimeout(minuteur);
    barre.classList.remove('instant');
  });
})();
