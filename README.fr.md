<p align="center"><img src="images/logo-byegen-10.png" alt="BYEGEN 1.0" width="520"></p>

<p align="center"><a href="README.md">Read in English</a></p>

<p align="center"><img src="images/screenshot.png" alt="Interface de ByeGen" width="900"></p>

# BYEGEN 1.0

Une photo + une voix → une vidéo où la personne parle : lèvres, tête et gestes animés par l'audio.
Tout tourne en local sur un Mac Apple Silicon.

- **Modèle** : [LongCat-Video-Avatar 1.6](https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.6) de Meituan, variante 4 bits ([`mlx-community/LongCat-Video-Avatar-1.6-q4`](https://huggingface.co/mlx-community/LongCat-Video-Avatar-1.6-q4)).
- **Code** : Rust uniquement. Tout le calcul passe par **WebGPU (wgpu) sur Metal**, avec des noyaux écrits en WGSL.
- **Aucune dépendance** Python, MLX ou ffmpeg à l'exécution.

## Premier résultat

<p align="center">
  <a href="images/sample-gaussian.mp4"><img src="images/sample-gaussian.gif" alt="Premier résultat de ByeGen avec le moteur gaussien : un avatar qui parle et fait des gestes" width="640"></a>
</p>

<p align="center">
  <em>Première vidéo sortie du moteur gaussien : 20 secondes en 448 × 256, à partir d'une photo et d'un
  enregistrement de voix, sur un MacBook Pro.<br>
  L'aperçu est muet et raccourci. <a href="images/sample-gaussian.mp4">Voir la vidéo complète avec le son.</a></em>
</p>

La tête, les mains et la bouche suivent la voix. L'image reste douce et le décor scintille encore un
peu : c'est exactement ce que les prochaines versions doivent corriger, et là que
[votre aide](#appel-à-contributions) compte.

## Prérequis

- Mac Apple Silicon. Développé et mesuré sur un MacBook Pro M5 Pro avec 24 Go de mémoire unifiée.
- Rust 1.85 ou plus récent (édition 2024).
- 30 Go libres pour les poids.

## Installation

```bash
git clone https://github.com/magictopic45/ByeGen.git && cd ByeGen
./scripts/download_weights.sh      # 27,5 Go vers archives/weights/, reprend après une coupure
cargo build --release
```

Le dossier `archives/` n'est pas versionné : il reçoit les poids, les vidéos produites et vos fichiers de test.
Un autre emplacement pour les poids peut être donné avec `BYEGEN_WEIGHTS=/chemin/LongCat-Video-Avatar-1.6-q4`.

## Utilisation

```bash
./target/release/byegen            # interface graphique
```

Dans la fenêtre : **Importer la photo**, **Importer l'audio**, puis **Exécuter**. La vidéo est écrite
dans `~/Movies/ByeGen/` (QuickTime `.mov`, Motion-JPEG + son PCM).

L'interface est en anglais par défaut ; les drapeaux sous le logo basculent en français (ou `--lang fr`
au lancement). Pour ajouter ou corriger un texte, modifier `lang/UK.json` et `lang/FR.json` puis recompiler.

L'interface affiche l'avancement, le découpage en segments, la charge réelle du GPU et des cœurs CPU,
et l'état des 48 blocs du réseau, colorés en 12 teintes selon leur avancement.

Sans interface :

```bash
./target/release/byegen run --image photo.png --audio voix.mp3 --seconds 5 --out archives/out/demo.mov
```

| Option | Rôle | Défaut |
|---|---|---|
| `--engine` | `gauss` (avatar gaussien guidé par LongCat) ou `full` (LongCat seul) | `gauss` |
| `--seconds` | durée maximale générée | tout l'audio |
| `--frames` | images par segment LongCat (29, 49 ou 93) | 29 |
| `--area` | surface d'une image de sortie, en pixels | 736 × 416 en `gauss`, 432 × 256 en `full` |
| `--guide-area` | surface du guide LongCat en mode `gauss` | 160 × 96 |
| `--no-focus` | guide sur toute l'image plutôt que sur le seul sujet | — |
| `--load` | charge GPU visée, en % (laisse de la marge au reste du Mac) | 75 |
| `--budget` | Go de blocs du réseau gardés sur le GPU | 11 |
| `--seed`, `--prompt` | graine, description de la scène | 42, prompt générique |

## Deux moteurs

**`full` : LongCat intégral.** Le réseau génère chaque image en entier. C'est la référence de qualité,
mais il est lent : environ 10 minutes de calcul par seconde de vidéo en 416 × 272.

**`gauss` : avatar gaussien guidé (par défaut).**

1. Un court repérage basse résolution trouve la zone qui bouge (le sujet). Le décor n'est jamais
   recalculé par le réseau.
2. LongCat génère sur cette zone seulement une vidéo « guide » en très basse résolution.
3. La photo devient un avatar de gaussiennes persistant, en pleine résolution.
4. À chaque image, un flux optique calculé sur tous les cœurs CPU déplace les gaussiennes. La forme
   et le mouvement (bouche, mains) viennent du guide ; la photo n'apporte que le détail fin, là où il
   correspond encore.
5. Le GPU projette, élimine, trie puis dessine tout l'avatar en **un seul appel de dessin indirect**,
   sans relecture CPU.

| Mesure, M5 Pro, voix de 5 s | Résultat |
|---|---|
| Moteur `gauss`, sortie 736 × 416, guide 160 × 96 | 664 s au total |
| Rendu gaussien seul | 18 à 21 ms par image |
| Moteur `full`, 1,16 s en 416 × 272 | 681 s |

Le gain du repérage du sujet n'est pas encore mesuré de bout en bout.

## Comment le modèle tient dans 24 Go

1. **Composants en séquence** : umT5-XXL (11 Go), Whisper, VAE puis DiT, chacun libéré avant le suivant.
2. **Flux des poids** (« layer offloading ») : les fichiers `.safetensors` sont mappés en mémoire. Les
   encodeurs sont envoyés au GPU couche par couche, et les blocs du DiT restent sur le GPU dans la
   limite du budget, les plus anciens étant évincés puis rechargés depuis le SSD.
3. **Poids 4 bits jamais décompressés** : `qlinear.wgsl` calcule directement sur les quartets empaquetés.
4. **Attention par tranches de requêtes** : aucune matrice d'attention complète en mémoire.
5. **Vidéo en segments** : le premier part de la photo, les suivants prolongent les 13 dernières
   images ; chaque segment est décodé et écrit dès qu'il est prêt.

## Vérifications

```bash
./target/release/byegen selftest                       # chaque noyau GPU comparé à une référence CPU
./target/release/byegen bench                          # débit des multiplications de matrices
./target/release/byegen vae-test photo.png sortie.png  # aller-retour dans le VAE (PSNR)
./target/release/byegen splat --image photo.png        # avatar gaussien statique : fidélité et temps par image
```

`BYEGEN_PROFILE=1` affiche le temps par noyau ; `BYEGEN_DEBUG=1` affiche les statistiques des activations.

## Organisation du code

| Fichier | Contenu |
|---|---|
| `src/gpu.rs` | périphérique wgpu, cache de noyaux, réserve de tampons, régulation de la charge |
| `src/shaders/*.wgsl` | noyaux : matmul 4 bits et bf16, attention, normes, conv3D causale, gaussiennes |
| `src/ops.rs` | enveloppes typées des noyaux |
| `src/weights.rs` | lecteur safetensors en mmap |
| `src/dit.rs` | DiT avatar : 48 blocs, RoPE 3D, LoRA DMD/OPSD à l'exécution, flux des blocs |
| `src/vae.rs` | VAE Wan 2.1 causal, encodage et décodage par morceaux |
| `src/umt5.rs`, `src/audio.rs` | encodeur de texte ; décodage audio, mel, Whisper-large-v3 |
| `src/splat.rs`, `src/motion.rs` | avatar gaussien et rendu GPU ; flux optique et suivi |
| `src/pipeline.rs` | enchaînement des deux moteurs et événements de progression |
| `src/video.rs` | écriture QuickTime en flux |
| `src/ui.rs` | interface egui |
| `src/i18n.rs`, `lang/UK.json`, `lang/FR.json` | traductions de l'interface (anglais par défaut, français) |

## Limites connues

- En mode `gauss`, la bouche est animée mais floue : elle ne fait que quelques pixels dans le guide.
- L'avatar gaussien est encore un plan : pas de profondeur, donc pas de changement de point de vue.
- Pas de séparation de voix : fournir une voix propre, sans musique.
- Un seul locuteur.
- Le bruit initial diffère de celui de MLX : à graine égale, la vidéo n'est pas identique à
  l'implémentation de référence.
- Sortie en Motion-JPEG ; l'encodage matériel H.265 (VideoToolbox) reste à faire.

## Appel à contributions

ByeGen est allé aussi loin qu'une personne et un portable pouvaient le mener pour une première version.
À partir d'ici, c'est un projet communautaire : je compte sur vous pour le porter plus loin.

Une grande partie de ce code a été écrite avec des assistants de programmation IA, et c'est le moyen le
plus rapide de le faire avancer. Si vous avez des crédits **Claude Fable 5.2** ou **Gemini 4 Neon**
disponibles, ou simplement le goût de ce genre de problème, choisissez un de ces chantiers :

| Chantier | Ce qui ferait la différence |
|---|---|
| **Rendu gaussien** | Une bouche et des dents nettes, une vraie profondeur pour que l'avatar ne soit plus un plan, un mouvement plus propre quand les mains passent devant le corps. |
| **Arrière-plan** | Une séparation nette entre le sujet et le décor, un décor parfaitement immobile, et un remplissage crédible de ce que le sujet découvre en bougeant. |
| **Accélération WebGPU et Metal sur Apple Silicon** | Des noyaux de multiplication de matrices, d'attention et de VAE plus rapides sur les puces ARM comme le M5 Pro. Aujourd'hui une étape du guide prend environ 11 secondes ; chaque gain raccourcit toutes les vidéos. |

Pour contribuer :

1. Ouvrez une issue pour dire ce que vous prenez, afin d'éviter les doublons.
2. Lancez `./target/release/byegen selftest` avant et après votre modification : chaque noyau GPU est
   comparé à une référence CPU.
3. Envoyez une pull request avec vos mesures (temps par étape, temps par image, ou une vidéo avant/après).

Les idées, les rapports de bugs et les essais sur d'autres Mac sont aussi précieux que le code.

## Soutenir le projet

ByeGen est un logiciel libre, créé par [Antoine MALLET](https://www.linkedin.com/in/metaversegt/), CEO de
ByeGen. S'il vous est utile, vous pouvez soutenir son développement par un
[don PayPal](https://paypal.me/idted/10EUR).

## Licence

Code sous licence MIT, voir [LICENSE](LICENSE). Les poids des modèles ne sont pas inclus et restent
soumis à leurs propres licences ; voir [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
