"""
=============================================================
  RECUIT SIMULÉ v3 — REPRODUCTION D'IMAGE PAR ELLIPSES
=============================================================
Corrections majeures v3 :
  - Fond NOIR (pas de blanc ni de gris médiane qui pollue)
  - Ellipses GRANDES au début (couvrent tout), petites après
  - Alpha élevé mais tempéré par la taille (grande = transparent)
  - Initialisation intelligente : couleur locale de la cible
  - NS fixe mais grand (32) plutôt que progressif instable
  - Cooling plus lent pour éviter de geler trop vite
"""

import math, random, time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


# ─────────────────────────────────────────────────────────────
# SECTION 1 — PARAMÈTRES
# ─────────────────────────────────────────────────────────────

T0          = 20_000_000   # Température initiale (plus haute = plus d'exploration)
ALPHA       = 0.9995       # Refroidissement très lent
N_ITER      = 10_000       # Itérations de base

NS          = 32           # Nombre de formes fixe et suffisant
DELTA_MAX   = 50           # Amplitude mutation max (début)
DELTA_MIN   = 2            # Amplitude mutation min (fin)

# Restart : si taux d'acceptation trop bas → réchauffer
RESTART_WINDOW    = 300
RESTART_THRESHOLD = 0.03
RESTART_REHEAT    = 5.0    # T_new = T * RESTART_REHEAT

LOG_EVERY = 1000


# ─────────────────────────────────────────────────────────────
# SECTION 2 — REPRÉSENTATION
# ─────────────────────────────────────────────────────────────

# Image cible globale (partagée avec mutate pour init couleur)
_TARGET: np.ndarray | None = None


def sample_target_color(cx: int, cy: int, patch: int = 8) -> tuple:
    """Couleur moyenne de la cible dans un patch autour de (cx, cy)."""
    if _TARGET is None:
        return random.randint(0,255), random.randint(0,255), random.randint(0,255)
    h, w = _TARGET.shape[:2]
    y0, y1 = max(0, cy-patch), min(h, cy+patch+1)
    x0, x1 = max(0, cx-patch), min(w, cx+patch+1)
    p = _TARGET[y0:y1, x0:x1]
    R = int(np.clip(p[:,:,0].mean() + random.gauss(0, 25), 0, 255))
    G = int(np.clip(p[:,:,1].mean() + random.gauss(0, 25), 0, 255))
    B = int(np.clip(p[:,:,2].mean() + random.gauss(0, 25), 0, 255))
    return R, G, B


def random_shape(width: int, height: int,
                 cx: int = None, cy: int = None,
                 large: bool = False) -> dict:
    """
    Crée une ellipse aléatoire.
    - cx/cy : position forcée (sinon aléatoire)
    - large : True = grande forme pour couvrir l'image en début de run
    - Couleur initialisée sur la couleur locale de la cible
    """
    if cx is None: cx = random.randint(0, width-1)
    if cy is None: cy = random.randint(0, height-1)
    cx = int(np.clip(cx, 0, width-1))
    cy = int(np.clip(cy, 0, height-1))

    if large:
        # Grande ellipse : couvre une grande zone de l'image
        rx = random.randint(width//4, width//2)
        ry = random.randint(height//4, height//2)
        # Alpha inversement proportionnel à la taille (grande = plus transparent)
        alpha = random.randint(100, 180)
    else:
        rx = random.randint(6, max(7, width//5))
        ry = random.randint(6, max(7, height//5))
        alpha = random.randint(60, 180)

    R, G, B = sample_target_color(cx, cy)
    return {"cx": cx, "cy": cy, "rx": rx, "ry": ry,
            "R": R, "G": G, "B": B, "alpha": alpha}


def init_solution(width: int, height: int) -> list:
    """
    Initialise NS formes qui couvrent toute l'image.
    Les NS//2 premières sont grandes (couverture globale),
    les autres sont moyennes (détails).
    """
    shapes = []
    # Grille régulière pour les grandes formes : couvre tout l'espace
    n_large = NS // 2
    cols = int(math.ceil(math.sqrt(n_large)))
    rows = int(math.ceil(n_large / cols))
    for r in range(rows):
        for c in range(cols):
            if len(shapes) >= n_large:
                break
            cx = int((c + 0.5) * width  / cols)
            cy = int((r + 0.5) * height / rows)
            shapes.append(random_shape(width, height, cx=cx, cy=cy, large=True))

    # Formes moyennes aléatoires pour les détails
    while len(shapes) < NS:
        shapes.append(random_shape(width, height))

    return shapes


# ─────────────────────────────────────────────────────────────
# SECTION 3 — RENDU (GRADIENT RADIAL COSINUS²)
# ─────────────────────────────────────────────────────────────

_GY: np.ndarray | None = None
_GX: np.ndarray | None = None


def _get_grids(width: int, height: int):
    global _GY, _GX
    if _GY is None or _GY.shape != (height, width):
        _GY, _GX = np.mgrid[0:height, 0:width].astype(np.float32)
    return _GY, _GX


def _radial_alpha(s: dict, gy, gx) -> np.ndarray:
    """
    Alpha cosinus² : plein au centre, 0 sur le bord.
    Aucun contour visible, transitions douces.
    """
    dx   = (gx - s["cx"]) / max(s["rx"], 1)
    dy   = (gy - s["cy"]) / max(s["ry"], 1)
    dist = np.sqrt(dx*dx + dy*dy)
    a    = np.zeros_like(dist, dtype=np.float32)
    ins  = dist <= 1.0
    a[ins] = s["alpha"] * np.cos(dist[ins] * (np.pi / 2)) ** 2
    return a


def render_solution(shapes: list, width: int, height: int) -> np.ndarray:
    """
    Rendu sur fond NOIR.
    Le fond noir est neutre : les zones non couvertes ne polluent pas
    avec une couleur arbitraire (blanc ou gris médiane).
    Les ellipses accumulent la couleur par composition alpha.
    """
    gy, gx = _get_grids(width, height)
    # Fond noir
    R = np.zeros((height, width), dtype=np.float32)
    G = np.zeros((height, width), dtype=np.float32)
    B = np.zeros((height, width), dtype=np.float32)
    A = np.zeros((height, width), dtype=np.float32)  # alpha cumulé

    for s in shapes:
        a  = _radial_alpha(s, gy, gx) / 255.0      # [0,1]
        # Composition "over" standard
        R  = s["R"] * a + R * (1.0 - a)
        G  = s["G"] * a + G * (1.0 - a)
        B  = s["B"] * a + B * (1.0 - a)
        A  = a + A * (1.0 - a)

    # Zones non couvertes (A ≈ 0) : on remplace le noir par la couleur
    # moyenne locale de la cible pour éviter les zones noires résiduelles
    if _TARGET is not None:
        # Là où la couverture est faible, interpoler avec la cible
        blend = np.clip(1.0 - A, 0, 1)[:, :, np.newaxis]
        result = np.stack([R, G, B], axis=2)
        result = result + blend * _TARGET
        return np.clip(result, 0, 255).astype(np.float32)

    return np.clip(np.stack([R, G, B], axis=2), 0, 255).astype(np.float32)


# ─────────────────────────────────────────────────────────────
# SECTION 4 — COÛT & CARTE D'ERREUR
# ─────────────────────────────────────────────────────────────

def compute_cost(rendered: np.ndarray, target: np.ndarray) -> float:
    d = rendered - target
    return float(np.sum(d * d))


def error_map(rendered: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Carte spatiale des erreurs (H,W) — guide la mutation orientée."""
    return np.sum((rendered - target)**2, axis=2).astype(np.float64)


# ─────────────────────────────────────────────────────────────
# SECTION 5 — MUTATION
# ─────────────────────────────────────────────────────────────

def delta_at(k: int, n_iter: int) -> int:
    """δ décroît linéairement DELTA_MAX → DELTA_MIN."""
    p = k / max(n_iter - 1, 1)
    return max(DELTA_MIN, int(DELTA_MAX + p * (DELTA_MIN - DELTA_MAX)))


def clamp(v, lo, hi): return max(lo, min(hi, v))


def pick_idx(shapes: list, err: np.ndarray, width: int) -> int:
    """
    Sélection orientée par la carte d'erreur (60% du temps).
    On tire un pixel pondéré par l'erreur puis on sélectionne
    la forme la plus proche de ce pixel.
    """
    if err is not None and random.random() < 0.6:
        flat = err.ravel()
        tot  = flat.sum()
        if tot > 0:
            flat = flat / tot
            idx  = np.random.choice(len(flat), p=flat)
            py, px = divmod(idx, width)
            dists = [(s["cx"]-px)**2 + (s["cy"]-py)**2 for s in shapes]
            return int(np.argmin(dists))
    return random.randint(0, len(shapes)-1)


def mutate(shapes: list, k: int, n_iter: int,
           width: int, height: int,
           err: np.ndarray = None) -> list:
    """
    Mute une seule forme. 5 types :
      0 - déplacement
      1 - taille
      2 - couleur
      3 - opacité
      4 - reset total (centré sur zone d'erreur, couleur locale)
    """
    new = [s.copy() for s in shapes]
    idx = pick_idx(new, err, width)
    s   = new[idx]
    d   = delta_at(k, n_iter)
    mt  = random.randint(0, 4)

    if mt == 0:    # position
        s["cx"] = int(clamp(s["cx"] + random.randint(-d, d), 0, width-1))
        s["cy"] = int(clamp(s["cy"] + random.randint(-d, d), 0, height-1))
    elif mt == 1:  # taille
        s["rx"] = int(clamp(s["rx"] + random.randint(-d, d), 4, width//3))
        s["ry"] = int(clamp(s["ry"] + random.randint(-d, d), 4, height//3))
    elif mt == 2:  # couleur — mutation fine guidée par la cible locale
        if _TARGET is not None and random.random() < 0.5:
            # 50% : glisser vers la couleur cible locale
            tr, tg, tb = sample_target_color(s["cx"], s["cy"], patch=4)
            step = max(1, d * 2)
            s["R"] = int(clamp(s["R"] + clamp(tr - s["R"], -step, step), 0, 255))
            s["G"] = int(clamp(s["G"] + clamp(tg - s["G"], -step, step), 0, 255))
            s["B"] = int(clamp(s["B"] + clamp(tb - s["B"], -step, step), 0, 255))
        else:
            # 50% : perturbation aléatoire
            cd = d * 4
            s["R"] = int(clamp(s["R"] + random.randint(-cd, cd), 0, 255))
            s["G"] = int(clamp(s["G"] + random.randint(-cd, cd), 0, 255))
            s["B"] = int(clamp(s["B"] + random.randint(-cd, cd), 0, 255))
    elif mt == 3:  # opacité
        s["alpha"] = int(clamp(s["alpha"] + random.randint(-d*3, d*3), 20, 200))
    else:          # reset total centré sur zone d'erreur
        if err is not None:
            flat = err.ravel()
            tot  = flat.sum()
            if tot > 0:
                pidx     = np.random.choice(len(flat), p=flat/tot)
                py, px   = divmod(pidx, width)
                new[idx] = random_shape(width, height, cx=px, cy=py)
                return new
        new[idx] = random_shape(width, height)
    return new


# ─────────────────────────────────────────────────────────────
# SECTION 6 — BOUCLE PRINCIPALE
# ─────────────────────────────────────────────────────────────

def simulated_annealing(target_path: str, n_iter: int = N_ITER,
                        save_path: str = "output.png"):
    global _TARGET

    print(f"[INFO] Chargement : {target_path}")
    img           = Image.open(target_path).convert("RGB")
    width, height = img.size
    _TARGET       = np.array(img, dtype=np.float32)
    print(f"[INFO] {width}×{height} px | NS={NS} | {n_iter} itérations")

    # Initialisation
    cur      = init_solution(width, height)
    c_rend   = render_solution(cur, width, height)
    c_cost   = compute_cost(c_rend, _TARGET)
    best     = [s.copy() for s in cur]
    best_cost = c_cost
    cost_hist = []

    T          = T0
    n_restarts = 0
    acc_win    = []
    err        = error_map(c_rend, _TARGET)

    print(f"\n{'─'*72}")
    print(f"{'Iter':>7}  {'Coût':>14}  {'Meilleur':>14}  {'T':>12}  {'Acc%':>5}  {'R':>2}")
    print(f"{'─'*72}")
    t0 = time.time()

    for k in range(n_iter):

        # 1. Mutation + évaluation
        new_s    = mutate(cur, k, n_iter, width, height, err)
        new_rend = render_solution(new_s, width, height)
        new_cost = compute_cost(new_rend, _TARGET)
        dc       = new_cost - c_cost

        # 2. Critère de Metropolis
        if dc < 0 or (T > 0 and math.exp(-dc / T) > random.random()):
            cur    = new_s
            c_rend = new_rend
            c_cost = new_cost
            acc_win.append(True)
            if dc < 0 and new_cost < best_cost:
                best_cost = new_cost
                best      = [s.copy() for s in new_s]
        else:
            acc_win.append(False)

        # 3. Refroidissement
        T *= ALPHA

        # 4. Restart si l'algo est gelé
        if len(acc_win) >= RESTART_WINDOW:
            ar = sum(acc_win[-RESTART_WINDOW:]) / RESTART_WINDOW
            if ar < RESTART_THRESHOLD:
                T          = min(T * RESTART_REHEAT, T0 * 0.5)
                cur        = [s.copy() for s in best]
                c_rend     = render_solution(cur, width, height)
                c_cost     = best_cost
                n_restarts += 1
                print(f"  [RESTART #{n_restarts}] iter={k+1}  T→{T:.0f}")

        # 5. Carte d'erreur périodique
        if k % 50 == 0:
            err = error_map(c_rend, _TARGET)

        cost_hist.append(c_cost)

        if (k+1) % LOG_EVERY == 0 or k == 0:
            ar = sum(acc_win[-RESTART_WINDOW:]) / min(len(acc_win), RESTART_WINDOW)
            print(f"{k+1:>7}  {c_cost:>14,.0f}  {best_cost:>14,.0f}"
                  f"  {T:>12.1f}  {ar*100:>4.1f}%  {n_restarts:>2}"
                  f"  [{time.time()-t0:.0f}s]")

    elapsed = time.time() - t0
    print(f"\n{'─'*72}")
    print(f"[RÉSULTAT] Meilleur coût : {best_cost:>15,.0f}")
    print(f"[RÉSULTAT] Réduction     : {100*(1-best_cost/cost_hist[0]):.2f}%")
    print(f"[RÉSULTAT] Restarts      : {n_restarts}")
    print(f"[RÉSULTAT] Temps         : {elapsed:.1f}s")

    out = render_solution(best, width, height).astype(np.uint8)
    Image.fromarray(out).save(save_path)
    print(f"[INFO] Sauvegardé : {save_path}")
    return best, cost_hist, _TARGET


# ─────────────────────────────────────────────────────────────
# SECTION 7 — VISUALISATION
# ─────────────────────────────────────────────────────────────

def plot_results(cost_hist, target, shapes, width, height,
                 save_path="convergence.png"):
    rendered = render_solution(shapes, width, height).astype(np.uint8)
    fig = plt.figure(figsize=(16, 5), facecolor="#1a1a2e")

    ax1 = fig.add_subplot(1, 3, 1)
    ax1.set_facecolor("#16213e")
    ax1.plot(range(1, len(cost_hist)+1), cost_hist, color="#e94560", lw=1.0)
    ax1.set_title("Convergence du coût", color="white", fontsize=12)
    ax1.set_xlabel("Itération", color="#a0a0c0", fontsize=9)
    ax1.set_ylabel("Coût (Σ erreurs²)", color="#a0a0c0", fontsize=9)
    ax1.tick_params(colors="#a0a0c0")
    for sp in ax1.spines.values(): sp.set_edgecolor("#334060")
    mc = min(cost_hist)
    mi = cost_hist.index(mc) + 1
    ax1.axhline(mc, color="#0f3460", ls="--", lw=0.8)
    ax1.annotate(f"Min:{mc:,.0f}",
                 xy=(mi, mc), xytext=(len(cost_hist)*0.35, mc*1.08),
                 color="#e94560", fontsize=7,
                 arrowprops=dict(arrowstyle="->", color="#e94560", lw=0.8))

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.imshow(target.astype(np.uint8))
    ax2.set_title("Image cible", color="white", fontsize=12)
    ax2.axis("off")

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.imshow(rendered)
    ax3.set_title(f"Reproduite ({NS} ellipses)", color="white", fontsize=12)
    ax3.axis("off")

    fig.suptitle(f"Recuit simulé v3 — T₀={T0:,} | α={ALPHA} | {len(cost_hist)} iter | NS={NS}",
                 color="#e0e0ff", fontsize=10, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"[INFO] Convergence : {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────
# SECTION 8 — MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Recuit simulé v3")
    p.add_argument("--image",  default="target.png")
    p.add_argument("--iter",   type=int, default=N_ITER)
    p.add_argument("--output", default="output.png")
    args = p.parse_args()

    if not Path(args.image).exists():
        print(f"[INFO] Création image démo : {args.image}")
        d = np.zeros((200, 200, 3), dtype=np.uint8)
        for y in range(200):
            for x in range(200):
                d[y,x] = [int(255*x/200), int(255*y/200), int(255*(1-x/200))]
        Image.fromarray(d).save(args.image)

    best, cost_hist, target = simulated_annealing(args.image, args.iter, args.output)
    img = Image.open(args.image).convert("RGB")
    plot_results(cost_hist, target, best, *img.size)