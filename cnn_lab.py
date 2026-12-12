"""
cnn_lab.py — Práctica 4: Redes Neuronales Convolucionales en CPU (Fashion-MNIST con PyTorch).

Partes (ver el documento de la práctica):
    python cnn_lab.py --part data --fake                      # verificación sin descargar nada
    python cnn_lab.py --part data                             # Parte 1: exploración de datos
    python cnn_lab.py --part baselines --epochs 3             # Parte 2: MLP vs CNN
    python cnn_lab.py --part ablation --ablation width --epochs 4 --seeds 0 1   # Parte 3
    python cnn_lab.py --part interpret --epochs 5             # Parte 4: modelo final + prueba (una sola vez)

Opciones para equipos lentos: --subset 10000 (usa 10,000 imágenes de entrenamiento), --threads N.

Los seis bloques del laboratorio están marcados con  >>> BLOQUE n  en los comentarios:
    1 SimpleCNN.__init__   2 SimpleCNN.forward   3 count_params
    4 run_epoch (paso de entrenamiento)   5 augment_batch   6 confusion_matrix
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

CLASES = ["Camiseta/top", "Pantalón", "Suéter", "Vestido", "Abrigo",
          "Sandalia", "Camisa", "Tenis", "Bolsa", "Botín"]
MEDIA, DESV = 0.2860, 0.3530          # calculadas con las 60,000 imágenes de entrenamiento de Fashion-MNIST
SEMILLA_PARTICION = 42                # FIJA: la partición train/val no cambia aunque cambie --seed
OUT = "outputs"


# =============================================================================
# Utilidades
# =============================================================================
def dispositivo():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def fijar_semilla(s):
    torch.manual_seed(s)
    np.random.seed(s)


def guardar_json(obj, nombre):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, nombre), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# =============================================================================
# Datos
# =============================================================================
def cargar_datos(fake=False, subset=None, raiz="data"):
    """
    Regresa tensores normalizados (N, 1, 28, 28) y etiquetas para train (55,000), val (5,000) y test (10,000).
    La normalización usa MEDIA y DESV del conjunto de ENTRENAMIENTO; el de prueba nunca se usa para calcular nada.
    """
    if fake:
        g = torch.Generator().manual_seed(0)
        def falso(n):
            return torch.rand(n, 1, 28, 28, generator=g), torch.randint(0, 10, (n,), generator=g)
        (xtr, ytr), (xva, yva), (xte, yte) = falso(2000), falso(500), falso(1000)
    else:
        from torchvision.datasets import FashionMNIST
        tr = FashionMNIST(raiz, train=True, download=True)
        te = FashionMNIST(raiz, train=False, download=True)
        x = tr.data.float().div(255).unsqueeze(1)
        y = tr.targets.clone()
        perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(SEMILLA_PARTICION))
        idx_va, idx_tr = perm[:5000], perm[5000:]
        xtr, ytr, xva, yva = x[idx_tr], y[idx_tr], x[idx_va], y[idx_va]
        xte, yte = te.data.float().div(255).unsqueeze(1), te.targets.clone()
    if subset:
        xtr, ytr = xtr[:subset], ytr[:subset]
    norm = lambda t: (t - MEDIA) / DESV
    return (norm(xtr), ytr), (norm(xva), yva), (norm(xte), yte)


def cargadores(datos, batch=64, seed=0):
    (xtr, ytr), (xva, yva), (xte, yte) = datos
    g = torch.Generator().manual_seed(seed)        # mismo orden de lotes para modelos con la misma semilla
    return (DataLoader(TensorDataset(xtr, ytr), batch_size=batch, shuffle=True, generator=g),
            DataLoader(TensorDataset(xva, yva), batch_size=512),
            DataLoader(TensorDataset(xte, yte), batch_size=512))


# =============================================================================
# Modelos
# =============================================================================
class MLP(nn.Module):
    """Línea base sin convoluciones: 784 -> 128 -> 64 -> 10 (109,386 parámetros)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))

    def forward(self, x):
        return self.net(x)


class SimpleCNN(nn.Module):
    """
    Conv(k×k, c1) -> [BN] -> ReLU -> MaxPool 2×2 -> Conv(k×k, c2) -> [BN] -> ReLU -> MaxPool 2×2
    -> Flatten (c2·7·7) -> Linear(→64) -> ReLU -> [Dropout p] -> Linear(64→10)
    Con c1=16, c2=32, k=3, sin BN ni dropout: 105,866 parámetros.
    """

    def __init__(self, c1=16, c2=32, kernel=3, use_bn=False, dropout=0.0):
        super().__init__()
        # >>> BLOQUE 1: capas según la tabla de la sección 3
        pad = kernel // 2                                  # "same": conserva 28×28 y 14×14
        bias = not use_bn                                  # con BatchNorm el sesgo sobra (BN tiene su propio β)

        def bloque(c_in, c_out):
            capas = [nn.Conv2d(c_in, c_out, kernel, padding=pad, bias=bias)]
            if use_bn:
                capas.append(nn.BatchNorm2d(c_out))
            capas += [nn.ReLU(), nn.MaxPool2d(2)]
            return capas

        self.features = nn.Sequential(*bloque(1, c1), *bloque(c1, c2))
        clasif = [nn.Flatten(), nn.Linear(c2 * 7 * 7, 64), nn.ReLU()]
        if dropout > 0:
            clasif.append(nn.Dropout(dropout))
        clasif.append(nn.Linear(64, 10))
        self.classifier = nn.Sequential(*clasif)

    def forward(self, x):
        # >>> BLOQUE 2: regresa LOGITS (sin softmax: CrossEntropyLoss ya aplica log-softmax)
        return self.classifier(self.features(x))


def count_params(model):
    # >>> BLOQUE 3: solo parámetros entrenables
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def params_por_parte(model):
    """Parámetros en convoluciones (features) vs. capas lineales (classifier)."""
    if not isinstance(model, SimpleCNN):
        return {"total": count_params(model)}
    return {"convolucionales": count_params(model.features), "lineales": count_params(model.classifier),
            "total": count_params(model)}


# =============================================================================
# Entrenamiento
# =============================================================================
def augment_batch(x, max_shift=2):
    """
    >>> BLOQUE 5: aumento de datos por imagen
      - desplazamiento aleatorio de -2 a +2 px en x y en y (lo que sale por un borde se rellena con fondo)
      - volteo horizontal con probabilidad 0.5
    x: (B, 1, 28, 28) ya normalizado. El fondo (pixel 0) normalizado vale -MEDIA/DESV.
    """
    B, _, H, W = x.shape
    fondo = -MEDIA / DESV
    p = max_shift
    xp = F.pad(x, (p, p, p, p), value=fondo)                       # (B, 1, H+2p, W+2p)
    dy = torch.randint(0, 2 * p + 1, (B,))
    dx = torch.randint(0, 2 * p + 1, (B,))
    filas = (dy[:, None] + torch.arange(H)[None, :])                # (B, H)
    cols = (dx[:, None] + torch.arange(W)[None, :])                 # (B, W)
    out = xp[torch.arange(B)[:, None, None], 0, filas[:, :, None], cols[:, None, :]].unsqueeze(1)
    voltear = torch.rand(B) < 0.5
    out[voltear] = out[voltear].flip(-1)
    return out


def run_epoch(model, loader, device, optimizer=None, augment=False):
    """
    Una pasada por el loader. Con optimizer: entrena (modo train); sin él: evalúa (modo eval, sin gradientes).
    Regresa (pérdida promedio, exactitud). En entrenamiento, ambas se acumulan MIENTRAS los pesos cambian.
    """
    entrenando = optimizer is not None
    model.train(entrenando)
    criterio = nn.CrossEntropyLoss()
    total_loss, aciertos, n = 0.0, 0, 0
    with torch.set_grad_enabled(entrenando):
        for x, y in loader:
            if entrenando and augment:
                x = augment_batch(x)
            x, y = x.to(device), y.to(device)
            # >>> BLOQUE 4: paso de entrenamiento
            logits = model(x)
            loss = criterio(logits, y)
            if entrenando:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            aciertos += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, aciertos / n


def fit(model, loaders, device, epochs, lr=1e-3, augment=False, verbose=True):
    """Entrena con Adam y regresa el historial por época (sin tocar el conjunto de prueba)."""
    tr, va, _ = loaders
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for e in range(1, epochs + 1):
        t0 = time.perf_counter()
        tl, ta = run_epoch(model, tr, device, opt, augment=augment)
        seg = time.perf_counter() - t0
        vl, vacc = run_epoch(model, va, device)
        hist.append({"epoca": e, "train_loss": tl, "train_acc": ta, "val_loss": vl, "val_acc": vacc, "seg": seg})
        if verbose:
            print(f"  época {e}: train_acc={ta:.4f}  val_acc={vacc:.4f}  ({seg:.1f} s)")
    return hist


def predecir(model, loader, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            ps.append(model(x.to(device)).argmax(1).cpu())
            ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def confusion_matrix(y_true, y_pred, n_clases=10):
    # >>> BLOQUE 6: conteos con np.add.at (sin ciclo sobre los ejemplos)
    cm = np.zeros((n_clases, n_clases), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


# =============================================================================
# Parte 1 — Datos
# =============================================================================
def part_data(args, device):
    datos = cargar_datos(args.fake, args.subset)
    (xtr, ytr), (xva, yva), (xte, yte) = datos
    print("Dispositivo:", device)
    for nombre, x in [("entrenamiento", xtr), ("validación", xva), ("prueba", xte)]:
        print(f"  {nombre}: {tuple(x.shape)}")
    conteo = {n: np.bincount(y.numpy(), minlength=10).tolist() for n, y in [("train", ytr), ("val", yva), ("test", yte)]}
    for n, c in conteo.items():
        print(f"  clases {n}: min={min(c)} max={max(c)}")
    # media y desviación reales del train sin normalizar (comprobación de MEDIA y DESV)
    crudo_tr = xtr * DESV + MEDIA
    info = {"dispositivo": str(device), "tamanos": {"train": len(ytr), "val": len(yva), "test": len(yte)},
            "conteo_por_clase": conteo, "media_train": round(crudo_tr.mean().item(), 4), "desv_train": round(crudo_tr.std().item(), 4),
            "mayoritaria_pct": round(100 * max(conteo["test"]) / len(yte), 2), "fake": args.fake, "subset": args.subset}
    guardar_json(info, "01_datos.json")
    fig, axes = plt.subplots(10, 8, figsize=(9, 12))
    for c in range(10):
        idx = (ytr == c).nonzero().flatten()[:8]
        for j, i in enumerate(idx):
            axes[c, j].imshow((xtr[i, 0] * DESV + MEDIA).numpy(), cmap="gray_r")
            axes[c, j].axis("off")
        axes[c, 0].set_title(CLASES[c], fontsize=8, loc="left")
    fig.suptitle("Fashion-MNIST: 8 ejemplos por clase (entrenamiento)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "01_muestras.png"), dpi=110)
    plt.close()
    print("Guardado outputs/01_muestras.png")
    return info


# =============================================================================
# Parte 2 — Línea base
# =============================================================================
def part_baselines(args, device):
    datos = cargar_datos(args.fake, args.subset)
    print("Prueba de cordura:", SimpleCNN()(torch.randn(8, 1, 28, 28)).shape, "| count_params(SimpleCNN()) =", count_params(SimpleCNN()))
    res, curvas = {}, {}
    for nombre, constructor in [("MLP", MLP), ("CNN", SimpleCNN)]:
        fijar_semilla(args.seed)
        modelo = constructor()
        print(f"{nombre}: {count_params(modelo):,} parámetros")
        hist = fit(modelo, cargadores(datos, args.batch, args.seed), device, args.epochs, args.lr)
        curvas[nombre] = hist
        res[nombre] = {**params_por_parte(modelo), "val_acc": hist[-1]["val_acc"], "train_acc": hist[-1]["train_acc"],
                       "seg_por_epoca": float(np.mean([h["seg"] for h in hist]))}
    print(f"\n{'Modelo':<6}{'Parámetros':>12}{'Val acc':>10}{'Train acc':>11}{'s/época':>9}")
    for n, r in res.items():
        print(f"{n:<6}{r['total']:>12,}{r['val_acc']:>10.4f}{r['train_acc']:>11.4f}{r['seg_por_epoca']:>9.1f}")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for n, h in curvas.items():
        ep = [x["epoca"] for x in h]
        axes[0].plot(ep, [x["train_loss"] for x in h], "o--", label=f"{n} train")
        axes[0].plot(ep, [x["val_loss"] for x in h], "o-", label=f"{n} val")
        axes[1].plot(ep, [x["train_acc"] for x in h], "o--", label=f"{n} train")
        axes[1].plot(ep, [x["val_acc"] for x in h], "o-", label=f"{n} val")
    axes[0].set_title("Pérdida"); axes[1].set_title("Exactitud")
    for ax in axes:
        ax.set_xlabel("época"); ax.legend(fontsize=8); ax.set_xticks(range(1, args.epochs + 1))
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "02_baselines_curvas.png"), dpi=120); plt.close()
    guardar_json({"opciones": vars(args), "resultados": res, "curvas": curvas}, f"02_baselines_seed{args.seed}.json")
    return res


# =============================================================================
# Parte 3 — Experimento controlado (ablación): solo cambia UN factor
# =============================================================================
FAMILIAS = {
    "width":   [("(8,16)", dict(c1=8, c2=16)), ("(16,32)", dict(c1=16, c2=32)), ("(32,64)", dict(c1=32, c2=64))],
    "kernel":  [("3×3", dict(kernel=3)), ("5×5", dict(kernel=5))],
    "bn":      [("sin BN", dict(use_bn=False)), ("con BN", dict(use_bn=True))],
    "dropout": [("p=0", dict(dropout=0.0)), ("p=0.3", dict(dropout=0.3)), ("p=0.5", dict(dropout=0.5))],
    "augment": [("sin aumento", dict()), ("con aumento", dict(augment=True))],
}


def part_ablation(args, device):
    datos = cargar_datos(args.fake, args.subset)
    filas = []
    for seed in args.seeds:
        for nombre, cfg in FAMILIAS[args.ablation]:
            cfg = dict(cfg)
            augment = cfg.pop("augment", False)
            fijar_semilla(seed)
            modelo = SimpleCNN(**cfg)
            print(f"[{args.ablation}] {nombre}  seed={seed}  ({count_params(modelo):,} parámetros)")
            hist = fit(modelo, cargadores(datos, args.batch, seed), device, args.epochs, args.lr, augment=augment)
            # exactitud de entrenamiento medida al FINAL (modo eval) para una brecha justa
            _, train_eval = run_epoch(modelo, DataLoader(TensorDataset(*datos[0]), batch_size=512), device)
            filas.append({"variante": nombre, "seed": seed, "parametros": count_params(modelo),
                          "val_acc": hist[-1]["val_acc"], "train_acc_epoca": hist[-1]["train_acc"],
                          "train_acc_eval": train_eval, "brecha_train_val": train_eval - hist[-1]["val_acc"],
                          "seg_por_epoca": float(np.mean([h["seg"] for h in hist])), "curva_val": [h["val_acc"] for h in hist]})
    print(f"\n{'Variante':<14}{'seed':>5}{'Parámetros':>12}{'Val acc':>9}{'Brecha':>8}{'s/época':>9}")
    for f in filas:
        print(f"{f['variante']:<14}{f['seed']:>5}{f['parametros']:>12,}{f['val_acc']:>9.4f}{f['brecha_train_val']:>8.4f}{f['seg_por_epoca']:>9.1f}")
    guardar_json({"familia": args.ablation, "opciones": vars(args), "resultados": filas}, f"03_ablation_{args.ablation}.json")
    variantes = [n for n, _ in FAMILIAS[args.ablation]]
    fig, ax = plt.subplots(figsize=(7, 4))
    for seed in args.seeds:
        ax.plot(variantes, [next(f["val_acc"] for f in filas if f["variante"] == v and f["seed"] == seed) for v in variantes],
                "o-", label=f"seed {seed}")
    ax.set_title(f"Ablación '{args.ablation}': exactitud de validación ({args.epochs} épocas)")
    ax.set_ylabel("val acc"); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(OUT, f"03_ablation_{args.ablation}.png"), dpi=120); plt.close()
    return filas


# =============================================================================
# Parte 4 — Modelo final, prueba (una sola vez) e interpretación
# =============================================================================
# Configuración elegida en la Parte 3 por exactitud de VALIDACIÓN (ver reporte):
#   ancho (32,64) y BatchNorm subieron la validación en las dos semillas;
#   5×5 no cambió nada (se queda 3×3, más barato); dropout y aumento la bajaron con 4 épocas.
CONFIG_FINAL = dict(c1=32, c2=64, kernel=3, use_bn=True, dropout=0.0)
AUMENTO_FINAL = False


def part_interpret(args, device):
    datos = cargar_datos(args.fake, args.subset)
    fijar_semilla(args.seed)
    modelo = SimpleCNN(**CONFIG_FINAL)
    loaders = cargadores(datos, args.batch, args.seed)
    print(f"Modelo final {CONFIG_FINAL}, aumento={AUMENTO_FINAL}: {count_params(modelo):,} parámetros")
    hist = fit(modelo, loaders, device, args.epochs, args.lr, augment=AUMENTO_FINAL)
    y, p = predecir(modelo, loaders[2], device)                       # ÚNICA evaluación en prueba
    cm = confusion_matrix(y, p)
    acc = float((y == p).mean())
    pares = []
    for i in range(10):
        for j in range(i + 1, 10):
            pares.append((int(cm[i, j] + cm[j, i]), CLASES[i], CLASES[j], int(cm[i, j]), int(cm[j, i])))
    pares.sort(reverse=True)
    print(f"\nExactitud en PRUEBA: {acc:.4f}   (validación final: {hist[-1]['val_acc']:.4f})")
    print("Pares más confundidos:")
    for tot, a, b, ab, ba in pares[:5]:
        print(f"  {a} <-> {b}: {tot}  ({a}->{b}: {ab}, {b}->{a}: {ba})")
    por_clase = {CLASES[i]: round(cm[i, i] / cm[i].sum(), 4) for i in range(10)}
    guardar_json({"config": CONFIG_FINAL, "aumento": AUMENTO_FINAL, "opciones": vars(args), "parametros": count_params(modelo),
                  "test_acc": acc, "val_acc_final": hist[-1]["val_acc"], "historial": hist, "matriz_confusion": cm.tolist(),
                  "exactitud_por_clase": por_clase,
                  "pares_mas_confundidos": [{"par": f"{a} <-> {b}", "total": t, "a_b": ab, "b_a": ba} for t, a, b, ab, ba in pares[:5]]},
                 "04_interpret.json")
    # Figura: matriz de confusión
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(CLASES, rotation=45, ha="right", fontsize=8); ax.set_yticklabels(CLASES, fontsize=8)
    ax.set_xlabel("Predicha"); ax.set_ylabel("Real"); ax.set_title(f"Matriz de confusión en prueba (exactitud {acc:.3f})")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "04_matriz_confusion.png"), dpi=120); plt.close()
    # Figura: filtros de la primera capa
    w = modelo.features[0].weight.detach().cpu()[:, 0]
    n = w.shape[0]
    cols = 8
    fig, axes = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(cols * 1.2, np.ceil(n / cols) * 1.3))
    for i, ax in enumerate(np.ravel(axes)):
        ax.axis("off")
        if i < n:
            ax.imshow(w[i], cmap="RdBu_r", vmin=-w.abs().max(), vmax=w.abs().max())
            ax.set_title(str(i), fontsize=7)
    fig.suptitle("Filtros de la primera capa (rojo = peso positivo, azul = negativo)")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "05_filtros.png"), dpi=120); plt.close()
    # Figura: mapas de activación de una imagen (después de ReLU en cada bloque)
    x0 = datos[2][0][:1].to(device)
    acts, h = [], x0
    modelo.eval()
    with torch.no_grad():
        for capa in modelo.features:
            h = capa(h)
            if isinstance(capa, nn.ReLU):
                acts.append(h[0].cpu())
    fig, axes = plt.subplots(3, 9, figsize=(13, 4.8))
    for ax in axes.ravel():
        ax.axis("off")
    axes[0, 0].imshow((x0[0, 0].cpu() * DESV + MEDIA), cmap="gray_r"); axes[0, 0].set_title(f"Entrada\n({CLASES[int(datos[2][1][0])]})", fontsize=8)
    for i in range(8):
        axes[1, i + 1].imshow(acts[0][i], cmap="viridis"); axes[1, i + 1].set_title(f"capa1 #{i}", fontsize=7)
        axes[2, i + 1].imshow(acts[1][i], cmap="viridis"); axes[2, i + 1].set_title(f"capa2 #{i}", fontsize=7)
    axes[1, 0].text(0.5, 0.5, "Capa 1\n28×28", ha="center", va="center"); axes[2, 0].text(0.5, 0.5, "Capa 2\n14×14", ha="center", va="center")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "06_activaciones.png"), dpi=120); plt.close()
    # Figura: ejemplos mal clasificados
    mal = np.flatnonzero(y != p)[:24]
    fig, axes = plt.subplots(3, 8, figsize=(12, 5.4))
    for ax, i in zip(axes.ravel(), mal):
        ax.imshow((datos[2][0][i, 0] * DESV + MEDIA).numpy(), cmap="gray_r"); ax.axis("off")
        ax.set_title(f"real: {CLASES[y[i]]}\npred: {CLASES[p[i]]}", fontsize=7)
    fig.suptitle("Ejemplos mal clasificados del conjunto de prueba")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "07_mal_clasificadas.png"), dpi=120); plt.close()
    print("Guardadas las figuras 04 a 07 en outputs/")
    return acc


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Laboratorio de CNN en CPU (Fashion-MNIST)")
    ap.add_argument("--part", required=True, choices=["data", "baselines", "ablation", "interpret"])
    ap.add_argument("--fake", action="store_true", help="datos sintéticos, sin descargar nada")
    ap.add_argument("--subset", type=int, default=None, help="usar solo N imágenes de entrenamiento")
    ap.add_argument("--threads", type=int, default=None, help="hilos de CPU para PyTorch")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="semillas para la ablación (por defecto: seed y seed+1)")
    ap.add_argument("--ablation", choices=list(FAMILIAS), default="width")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    if args.seeds is None:
        args.seeds = [args.seed, args.seed + 1]
    if args.threads:
        torch.set_num_threads(args.threads)
    os.makedirs(OUT, exist_ok=True)
    device = dispositivo()
    print(f"Dispositivo: {device} | hilos: {torch.get_num_threads()} | PyTorch {torch.__version__}")
    {"data": part_data, "baselines": part_baselines, "ablation": part_ablation, "interpret": part_interpret}[args.part](args, device)


if __name__ == "__main__":
    main()
