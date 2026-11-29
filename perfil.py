"""Estuda a bateria de cada música e confere cada batida contra esse estudo.

Passo 1 — APRENDER: para cada peça (bumbo, caixa, tom1.., chimbal, ride, crash...), pega as
batidas mais claras (fortes e isoladas, sem outra peça junto) e calcula a "impressão digital"
de frequências da peça NESTA bateria (espectro médio em escala mel dos primeiros ~70 ms).

Passo 2 — CONFERIR: cada instante com batidas é decomposto (mínimos quadrados não-negativos)
como soma das impressões digitais. Assim sabemos quanto de cada peça realmente soou:
  - batida cuja peça quase não aparece no som e é fraca  -> eco/vazamento, sai
  - batida rotulada como um tom, mas o som é claramente de outro tom -> troca de tom
    (pratos não são trocados: o som deles se sobrepõe e a impressão digital confunde)
"""
import numpy as np
import librosa
from scipy.optimize import nnls

SR = 44100
N_MELS = 64
JANELA = 0.07


def familia(p):
    if p.startswith("tom"):
        return "tom"
    if p.startswith(("hh", "ride", "crash")):
        return "prato"
    return p


def espectro(y, t):
    i = int(t * SR)
    tr = y[max(0, i - int(0.005 * SR)): i + int(JANELA * SR)]
    if len(tr) < 1024:
        tr = np.pad(tr, (0, 1024 - len(tr)))
    S = np.abs(librosa.stft(tr, n_fft=2048, hop_length=512, center=True)) ** 2
    M = librosa.feature.melspectrogram(S=S, sr=SR, n_mels=N_MELS, fmin=30, fmax=16000)
    return np.sqrt(M.mean(axis=1))                         # magnitude (aditiva o suficiente)


AMOSTRAS = {}  # nº de batidas usadas para estudar cada peça
_EQ = None   # equalização por banda (mediana de todas as batidas da música)


def eq(s):
    return s / _EQ if _EQ is not None else s


def aprender(y, ataques, min_isol=0.06):
    """ataques: lista (peca, nota, t, forca). Retorna {peca: impressão digital normalizada}."""
    global _EQ
    tempos = np.array(sorted(t for _, _, t, _ in ataques))
    # equaliza: divide cada banda pela sua mediana em todas as batidas -> realça o que diferencia
    amostra = tempos[:: max(1, len(tempos) // 400)]
    _EQ = np.median(np.array([espectro(y, t) for t in amostra]), axis=0) + 1e-9
    modelos, info = {}, {}
    for peca in sorted({a[0] for a in ataques}):
        dela = [a for a in ataques if a[0] == peca]
        isoladas = []
        for _, _, t, f in dela:
            viz = tempos[(tempos > t - min_isol) & (tempos < t + min_isol)]
            if len(viz) <= 1 and f >= 0.35:
                isoladas.append(t)
        usar = isoladas if len(isoladas) >= 3 else [t for _, _, t, f in sorted(dela, key=lambda a: -a[3])[:20]]
        if not usar:
            continue
        E = np.array([eq(espectro(y, t)) for t in usar[:60]])
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
        m = np.median(E, axis=0)
        modelos[peca] = m / (np.linalg.norm(m) + 1e-12)
        AMOSTRAS[peca] = len(usar)
        freqs = librosa.mel_frequencies(n_mels=N_MELS, fmin=30, fmax=16000)
        info[peca] = {"amostras": len(usar), "banda_caracteristica_hz": round(float(freqs[np.argmax(m)])),
                      "centroide_hz": round(float((freqs * m).sum() / m.sum()))}
    return modelos, info


def conferir(y, ataques, modelos, notas_kit, fracas=None):
    """Retorna (ataques corrigidos, estatísticas).
    fracas: {peça: limiar} — batidas abaixo do limiar só ficam se o som for mesmo dessa peça."""
    fracas = fracas or {}
    fracas_ok, fracas_fora, ghost_tempos = 0, 0, set()
    pecas = list(modelos)
    T = np.stack([modelos[p] for p in pecas], axis=1)
    grupos = {}
    for a in ataques:
        grupos.setdefault(round(a[2], 3), []).append(list(a))
    saida, trocas, ecos = [], 0, 0
    for t, grupo in grupos.items():
        s = eq(espectro(y, t))
        x, _ = nnls(T, s)
        total = x.sum() + 1e-12
        parte = {p: x[i] / total for i, p in enumerate(pecas)}
        presentes = {a[0] for a in grupo}
        for a in grupo:
            p, f = a[0], a[3]
            if p not in parte:
                saida.append(tuple(a)); continue
            if p in fracas and f < fracas[p]:
                # batida fraca: precisa soar como esta peça (parcela relevante no som)
                if parte[p] >= 0.25:
                    fracas_ok += 1; ghost_tempos.add(round(a[2], 3)); saida.append(tuple(a))
                else:
                    fracas_fora += 1
                continue
            # troca só entre TONS (pratos se sobrepõem e confundem a impressão digital),
            # e só para peças bem estudadas (>= 8 batidas de exemplo)
            alt = None
            if familia(p) == "tom":
                alt = max((q for q in pecas if familia(q) == "tom" and q != p and q not in presentes
                           and AMOSTRAS.get(q, 0) >= 8), key=lambda q: parte[q], default=None)
            if alt and parte[alt] > 4 * parte[p] and parte[alt] > 0.20 and f < 0.8:
                a[0] = alt; a[1] = notas_kit.get(alt, a[1]); trocas += 1
                presentes.add(alt)
            elif len(grupo) == 1 and parte[p] < 0.02 and f < 0.4:   # eco = batida sozinha que quase não soa
                ecos += 1
                continue
            saida.append(tuple(a))
    saida.sort(key=lambda a: a[2])
    return saida, {"trocas": trocas, "ecos": ecos, "fracas_ok": fracas_ok, "fracas_fora": fracas_fora,
                   "ghost_tempos": ghost_tempos}
