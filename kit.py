"""Descobre o kit de bateria de cada música.

Cada trilha do DrumSep (toms, hh, crash, ...) pode conter várias peças físicas.
Para cada ataque medimos características do som e agrupamos com Gaussian Mixture,
escolhendo o número de peças pelo BIC (o modelo mais simples que explica bem os dados).

  toms  -> 1..5 tons, separados pela altura (Hz)      -> ordenados do agudo ao grave
  hh    -> fechado / aberto, separado pela duração do som
  crash -> 1..2 pratos de ataque, separados pelo brilho (centroide espectral)
  ride  -> corpo / cúpula (bell), separado pelo brilho
"""
import numpy as np
from sklearn.mixture import GaussianMixture

SR = 44100

# como cada trilha pode se dividir
REGRAS = {
    "toms":  {"max": 5, "feat": ["altura"],           "ordem": "altura", "sep_min": 1.3},
    "hh":    {"max": 2, "feat": ["decaimento", "brilho"], "ordem": "decaimento", "sep_min": 0.0},
    "crash": {"max": 2, "feat": ["brilho"],           "ordem": "brilho", "sep_min": 0.0},
    "ride":  {"max": 2, "feat": ["brilho", "decaimento"], "ordem": "brilho", "sep_min": 0.0},
}

# nota GM, posição na pauta (meios-espaços a partir da linha de cima), cabeça em x, nome
GM = {
    "kick":  (36, 7, False, "Bumbo"),
    "snare": (38, 3, False, "Caixa"),
    "hh_fechado": (42, -1, True, "Chimbal"),
    "hh_aberto":  (46, -1, True, "Chimbal aberto"),
    "ride":       (51, 0, True, "Ride"),
    "ride_cupula": (53, 0, True, "Ride (cúpula)"),
    "crash1": (49, -2, True, "Crash"),
    "crash2": (57, -3, True, "Crash 2"),
}
# tipos extras que o usuário pode atribuir no estudo do kit
GM.update({
    "splash": (55, -3, True, "Splash"),
    "china": (52, -3, True, "China"),
    "cowbell": (56, -1, False, "Cowbell"),
    "caixa_aro": (40, 3, True, "Caixa (aro/rimshot)"),
    "caixa_cross": (37, 3, True, "Cross-stick"),
    "timbale_agudo": (65, 0, False, "Timbale agudo"),
    "timbale_grave": (66, 1, False, "Timbale grave"),
    "hh_pe": (44, 9, True, "Chimbal (pé)"),
    "surdo": (41, 6, False, "Surdo"),
})
TRILHA_DA_PECA = lambda p: ("toms" if p.startswith("tom") else "hh" if p.startswith("hh") else
                           "ride" if p.startswith("ride") else "crash" if p.startswith("crash") else p)

# tons do agudo ao grave: (nota GM, posição)
TONS_GM = [(50, 0), (48, 1), (47, 2), (45, 4), (43, 5), (41, 6)]


def caracteristicas(y, t, ate_proximo=0.40):
    """ate_proximo: tempo até o próximo ataque — o decaimento é medido só antes dele."""
    i = int(t * SR)
    curto = y[i + int(0.005 * SR): i + int(0.09 * SR)]
    janela = max(0.05, min(0.40, ate_proximo * 0.9))
    longo = y[i: i + int(janela * SR)]
    if len(curto) < 512 or len(longo) < int(0.05 * SR):
        return None
    n = 16384
    esp = np.abs(np.fft.rfft(curto * np.hanning(len(curto)), n=n))
    f = np.fft.rfftfreq(n, 1 / SR)
    faixa = (f >= 50) & (f <= 500)
    altura = f[faixa][np.argmax(esp[faixa])]
    # altura mais confiável: YIN na parte sustentada (40 ms em diante), onde o vazamento do bumbo pesa menos
    sust = y[i + int(0.04 * SR): i + int(max(0.09, min(0.35, ate_proximo - 0.01)) * SR)]
    if len(sust) >= 2048:
        import librosa
        f0 = librosa.yin(sust, fmin=50, fmax=400, sr=SR, frame_length=2048)
        altura = float(np.median(f0))
    brilho = float((f * esp).sum() / (esp.sum() + 1e-12))
    env = np.abs(longo)
    ini = env[: int(0.03 * SR)].mean() + 1e-9
    # energia na metade final da janela, comparada ao ataque
    fim = env[len(env) // 2:].mean()
    return {"altura": 12 * np.log2(altura / 55.0),      # semitons acima de A1
            "brilho": 12 * np.log2(max(brilho, 50) / 55.0),
            "decaimento": float(np.log10(fim / ini + 1e-6))}


TONS_FORCADOS = None   # definido por --tons N (o usuário conhece a bateria)


def chimbal_aberto(y, ataques):
    """Chimbal aberto = batida que soa bem mais longa que o normal DESTA música.
    Usa z-score robusto (mediana/MAD) do decaimento, medido só até a próxima batida
    e apenas quando há espaço suficiente (>= 120 ms) para o som abrir."""
    tempos = [t for t, _ in ataques] + [1e9]
    dec = []
    for i, (t, fo) in enumerate(ataques):
        gap = tempos[i + 1] - t
        c = caracteristicas(y, t, gap) if gap >= 0.12 else None
        dec.append(c["decaimento"] if c else None)
    validos = np.array([d for d in dec if d is not None])
    if len(validos) < 10:
        return [False] * len(ataques)
    med = np.median(validos); mad = np.median(np.abs(validos - med)) * 1.4826 + 1e-6
    return [d is not None and (d - med) / mad > 2.5 and d > -0.6 for d in dec]


def tons_por_picos(alturas, max_tons=5, sep=1.0):
    """Cada tambor é afinado numa nota: conta os picos do histograma de alturas (em semitons)."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks
    a = np.asarray(alturas)
    bins = np.arange(a.min() - 2, a.max() + 2, 0.1)
    h, _ = np.histogram(a, bins=bins)
    hs = gaussian_filter1d(h.astype(float), 2.5)        # suaviza ~0.25 semitom (tons podem estar a ~1 semitom)
    picos, prop = find_peaks(hs, prominence=hs.max() * 0.08, distance=int(sep / 0.1))
    picos = picos[np.argsort(-prop["prominences"])][:max_tons]
    # pico precisa juntar batidas suficientes
    centros = sorted((bins[p] + 0.05 for p in picos), reverse=True)
    rot = np.argmin(np.abs(a[:, None] - np.array(centros)[None]), axis=1)
    cont = np.bincount(rot, minlength=len(centros))
    centros = [c for c, k in zip(centros, cont) if k >= max(3, 0.03 * len(a))] or [float(np.median(a))]
    rot = np.argmin(np.abs(a[:, None] - np.array(centros)[None]), axis=1)
    return rot, centros


def validar_alternancia(tempos, rot, centros, janela=0.35):
    """Dois tons vizinhos só são tambores diferentes se o baterista alterna entre eles
    em batidas seguidas (viradas/padrões). Senão, é o mesmo tambor variando — junta."""
    rot = np.array(rot); centros = list(centros)
    while len(centros) > 1:
        juntou = False
        for a in range(len(centros) - 1):
            b = a + 1
            if centros[a] - centros[b] >= 2.5:        # bem distantes: claramente diferentes
                continue
            trans = sum(1 for i in range(len(tempos) - 1)
                        if tempos[i + 1] - tempos[i] < janela and {rot[i], rot[i + 1]} == {a, b})
            envolv = sum(1 for i in range(len(tempos) - 1)
                         if tempos[i + 1] - tempos[i] < janela and (rot[i] in (a, b) or rot[i + 1] in (a, b)))
            if envolv == 0 or trans / envolv < 0.15:
                n_a, n_b = np.sum(rot == a), np.sum(rot == b)
                centros[a] = (centros[a] * n_a + centros[b] * n_b) / max(1, n_a + n_b)
                rot[rot == b] = a; rot[rot > b] -= 1; del centros[b]
                juntou = True
                break
        if not juntou:
            break
    return rot, centros


def agrupar(trilha, y, ataques):
    """Retorna (lista de (subpeça, t, força), perfil) para uma trilha."""
    if trilha == "toms":
        tempos = [t for t, _ in ataques] + [1e9]
        ok = [(t, fo, caracteristicas(y, t, tempos[i + 1] - t)) for i, (t, fo) in enumerate(ataques)]
        ok = [(t, fo, c) for t, fo, c in ok if c]
        if not ok:
            return [], None
        alturas = np.array([c["altura"] for _, _, c in ok])
        if TONS_FORCADOS:
            # número de tons informado pelo usuário: divide as alturas em k grupos (k-means 1D)
            k = min(TONS_FORCADOS, len(alturas))
            centros = np.quantile(alturas, np.linspace(0.1, 0.9, k))
            for _ in range(50):
                rot = np.argmin(np.abs(alturas[:, None] - centros[None]), axis=1)
                centros = np.array([alturas[rot == j].mean() if np.any(rot == j) else centros[j] for j in range(k)])
            centros = sorted(centros, reverse=True)                   # agudo -> grave
            rot = np.argmin(np.abs(alturas[:, None] - np.array(centros)[None]), axis=1)
        else:
            rot, centros = tons_por_picos(alturas)
            rot, centros = validar_alternancia([t for t, _, _ in ok], rot, centros)
        rotulados = [(t, fo, int(r)) for (t, fo, _), r in zip(ok, rot)]
        return _rotular("toms", rotulados, centros), {
            "trilha": "toms", "pecas": len(centros), "centros": [round(float(c), 2) for c in centros], "medida": "altura"}
    if trilha == "hh":
        aberto = chimbal_aberto(y, ataques)
        out = []
        for (t, fo), ab in zip(ataques, aberto):
            nome = "hh_aberto" if ab else "hh_fechado"
            nota, pos, x, _ = GM[nome]; out.append((nome, nota, t, fo, pos, x))
        n_ab = sum(aberto)
        return out, {"trilha": "hh", "pecas": 2 if n_ab else 1, "centros": [], "medida": "decaimento", "abertos": n_ab}
    regra = REGRAS[trilha]
    feats, ok = [], []
    tempos = [t for t, _ in ataques] + [1e9]
    for idx, (t, fo) in enumerate(ataques):
        c = caracteristicas(y, t, tempos[idx + 1] - t)
        if c:
            feats.append([c[k] for k in regra["feat"]]); ok.append((t, fo, c))
    if len(ok) < 6:
        return _rotular(trilha, [(t, fo, 0) for t, fo, _ in ok], [0.0]), None
    X = np.array(feats)
    Xn = (X - X.mean(0)) / (X.std(0) + 1e-9)
    melhor, bic_min = None, np.inf
    for k in range(1, regra["max"] + 1):
        if len(X) < k * 4:
            break
        gm = GaussianMixture(k, covariance_type="diag", n_init=3, random_state=0).fit(Xn)
        rot = gm.predict(Xn)
        cont = np.bincount(rot, minlength=k)
        if k > 1 and cont.min() < max(3, 0.03 * len(X)):
            continue                                  # grupo minúsculo = provável ruído
        idx = regra["feat"].index(regra["ordem"])
        centros = np.array([X[rot == j, idx].mean() for j in range(k)])
        if k > 1 and np.min(np.diff(np.sort(centros))) < regra["sep_min"]:
            continue                                  # peças distintas precisam soar diferente
        bic = gm.bic(Xn)
        if bic < bic_min - 10:                         # só aceita mais peças se melhorar de verdade
            melhor, bic_min = (rot, centros), bic
    rot, centros = melhor
    ordem = list(np.argsort(-centros))                 # maior valor primeiro
    # peças "especiais" (chimbal aberto, cúpula do ride) têm que ser minoria; senão não confia na divisão
    if trilha in ("hh", "ride") and len(centros) == 2:
        if np.sum(rot == ordem[0]) > 0.4 * len(rot):
            rot = np.zeros_like(rot); centros = np.array([X[:, 0].mean()]); ordem = [0]
    rank = {g: i for i, g in enumerate(ordem)}
    rotulados = [(t, fo, rank[r]) for (t, fo, _), r in zip(ok, rot)]
    return _rotular(trilha, rotulados, sorted(centros, reverse=True)), {
        "trilha": trilha, "pecas": len(centros),
        "centros": [round(float(c), 2) for c in sorted(centros, reverse=True)],
        "medida": regra["ordem"]}


def _rotular(trilha, rotulados, centros):
    k = len(centros)
    out = []
    for t, fo, r in rotulados:
        if trilha == "toms":
            # espalha k tons pela tabela GM (agudo..grave)
            idx = [0] if k == 1 else np.round(np.linspace(0, len(TONS_GM) - 1, k)).astype(int)
            nome = f"tom{r + 1}"
            nota, pos = TONS_GM[idx[r]]
            out.append((nome, nota, t, fo, pos, False))
        elif trilha == "hh":
            nome = "hh_aberto" if (k == 2 and r == 0) else "hh_fechado"   # decaimento maior = aberto
            nota, pos, x, _ = GM[nome]; out.append((nome, nota, t, fo, pos, x))
        elif trilha == "crash":
            nome = f"crash{r + 1}"
            nota, pos, x, _ = GM[nome]; out.append((nome, nota, t, fo, pos, x))
        elif trilha == "ride":
            nome = "ride_cupula" if (k == 2 and r == 0) else "ride"       # mais brilhante = cúpula
            nota, pos, x, _ = GM[nome]; out.append((nome, nota, t, fo, pos, x))
    return out


def descrever(perfis):
    linhas = []
    for p in perfis:
        if not p:
            continue
        if p["trilha"] == "toms":
            hz = [55 * 2 ** (c / 12) for c in p["centros"]]
            linhas.append(f"{p['pecas']} tom(s): " + ", ".join(f"{h:.0f}Hz" for h in hz))
        elif p["trilha"] == "hh":
            linhas.append(f"chimbal fechado + aberto ({p.get('abertos', '?')}x)" if p["pecas"] == 2 else "chimbal (só fechado)")
        elif p["trilha"] == "crash":
            linhas.append(f"{p['pecas']} crash(es)")
        elif p["trilha"] == "ride":
            linhas.append("ride + cúpula" if p["pecas"] == 2 else "ride")
    return "; ".join(linhas)
