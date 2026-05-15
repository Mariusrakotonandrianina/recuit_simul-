# Recuit Simulé — Reproduction d'Image par Ellipses

Reproduit une image cible en optimisant NS ellipses (position, taille, couleur,
opacité) par l'algorithme de recuit simulé.

---

## Structure du projet

```
simulated_annealing_image/
├── simulated_annealing.py   # Script principal
├── requirements.txt         # Dépendances Python
├── README.md                # Ce fichier
├── target.png               # Image cible (à placer ici)
├── output.png               # Image résultante (générée)
└── convergence.png          # Courbe de convergence (générée)
```

---

## Installation

### 1. Cloner / télécharger les fichiers

```bash
mkdir simulated_annealing_image
cd simulated_annealing_image
# (placer les fichiers ici)
```

### 2. Créer un environnement virtuel (recommandé)

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

---

## Utilisation

### Cas 1 — Avec votre propre image cible

```bash
# Placer votre image dans le dossier, puis :
python simulated_annealing.py --image ma_photo.jpg
```

### Cas 2 — Sans image (génère un dégradé de démo)

```bash
python simulated_annealing.py
```

### Cas 3 — Paramètres personnalisés

```bash
python simulated_annealing.py \
    --image   target.png  \
    --iter    10000        \
    --output  result.png
```

---

## Paramètres du recuit simulé

| Paramètre | Valeur | Justification |
|-----------|--------|---------------|
| T₀ | 19 990 000 | Aligné sur les ΔC typiques (millions) |
| α | 0.9993 | Refroidissement lent (~1500 pas pour ×½) |
| Itérations | 10 000+ | Minimum recommandé, augmentable librement |
| δ adaptatif | 44→4 px | Grand (exploration) → petit (exploitation) |
| NS | 32 | Nombre d'ellipses |
| Coût | Σ(err²) RGB | Erreur quadratique totale |
| Voisinage | 5 types | Position, taille, couleur, alpha, reset |

---

## Exemple de sortie console

```
[INFO] Chargement : target.png
[INFO] 200×200 px | NS=32 | 10000 itérations
────────────────────────────────────────────────────────────────────────
   Iter            Coût        Meilleur             T   Acc%   R
────────────────────────────────────────────────────────────────────────
      1      21,368,946      20,922,460    19990000.0  100.0%   0
   5000       2,663,714         958,400     1640673.9   95.7%   0
  10000       1,092,052         608,278      134590.5   92.7%   0
────────────────────────────────────────────────────────────────────────
[RÉSULTAT] Meilleur coût :         608,278
[RÉSULTAT] Réduction     : 97.15%
[RÉSULTAT] Temps         : 102.9s
```

---

## Conseils pour de meilleurs résultats

- **Réduire l'image** à 100–200px avant de l'utiliser (plus rapide)
- **Augmenter `--iter`** à 10 000–50 000 pour une meilleure convergence
- **Augmenter NS** (nombre de formes) dans le script pour plus de détails
- Images avec des **couleurs franches et formes simples** convergent plus vite

---

## Dépendances

- **Python 3.9+**
- **NumPy** — calcul vectoriel (coût, tableaux pixels)
- **Pillow** — rendu des ellipses avec alpha, chargement/sauvegarde images
- **Matplotlib** — visualisation de la convergence

Aucune dépendance à OpenCV.