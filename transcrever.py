"""Transcreve a bateria separada (separado/melhor/<musica>/bateria/*.wav) em MIDI + JSON.

Etapas:
  1. Batidas e BPM a partir de drums.wav (librosa beat tracking)
  2. Ataques (onsets) em cada peça, com limiar por peça e rejeição de vazamento
  3. Quantização em semicolcheias (ou tercinas) DENTRO de cada tempo -> acompanha variação de BPM
  4. MIDI General MIDI canal 10, com mapa de tempo que segue o áudio

Uso: python transcrever.py rewrite [keep ...]
"""
import sys
import json
from pathlib import Path

import numpy as np
import librosa
import mido

import kit as kitmod

SR = 44100
HOP = 256

LIMIAR_GHOST = 0.05   # caixa é detectada até aqui; abaixo do limiar normal precisa provar que é caixa

# peça -> (nota GM, limiar relativo, intervalo mínimo entre batidas em s)
PECAS = {
    "kick":  (36, 0.20, 0.07),
    "snare": (38, 0.18, 0.06),
    "toms":  (47, 0.30, 0.07),
    "hh":    (42, 0.15, 0.04),
    "ride":  (51, 0.25, 0.06),
    "crash": (49, 0.35, 0.15),
}


def carregar_mono(path):
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    return y


def detectar_batidas(drums):
    tempo, beats = librosa.beat.beat_track(y=drums, sr=SR, hop_length=HOP, units="time", tightness=120)
    tempo = float(np.atleast_1d(tempo)[0])
    beats = np.asarray(beats)
    # estende a grade para antes da primeira e depois da última batida
    passo = 60.0 / tempo
    antes = np.arange(beats[0] - passo, -passo, -passo)[::-1]
    dur = len(drums) / SR
    depois = np.arange(beats[-1] + passo, dur + passo, passo)
    return tempo, np.concatenate([antes, beats, depois])


def detectar_ataques(y, limiar_rel, min_dist):
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP, aggregate=np.median)
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    if env.max() <= 0:
        return []
    env = env / env.max()
    frames = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=HOP,
                                        backtrack=False, delta=0.03, normalize=False,
                                        wait=max(1, int(min_dist * SR / HOP)))
    ref_rms = np.percentile(rms[rms > 0], 99) if np.any(rms > 0) else 1.0
    out = []
    for f in frames:
        pico = rms[f:f + 6].max() if f < len(rms) else 0
        forca = pico / ref_rms
        if forca >= limiar_rel:            # descarta vazamento fraco
            out.append((librosa.frames_to_time(f, sr=SR, hop_length=HOP), float(min(forca, 1.0))))
    return out


def quantizar(t, grade):
    """Retorna posição em batidas (float) encaixada em 1/4 ou 1/3 do tempo."""
    i = int(np.clip(np.searchsorted(grade, t) - 1, 0, len(grade) - 2))
    ini, fim = grade[i], grade[i + 1]
    frac = (t - ini) / (fim - ini)
    q4 = round(frac * 4) / 4
    q3 = round(frac * 3) / 3
    # só usa tercina se encaixar claramente melhor
    q = q3 if abs(frac - q3) < abs(frac - q4) * 0.5 else q4
    return i + q


def gerar_midi(notas, grade, destino, ppq=480):
    mid = mido.MidiFile(ticks_per_beat=ppq)
    trk = mido.MidiTrack(); mid.tracks.append(trk)
    trk.append(mido.MetaMessage("track_name", name="Bateria"))
    trk.append(mido.MetaMessage("time_signature", numerator=4, denominator=4))
    eventos = []
    # mapa de tempo: um evento por batida, para o MIDI acompanhar o áudio
    for i in range(len(grade) - 1):
        bpm = 60.0 / max(grade[i + 1] - grade[i], 1e-3)
        eventos.append((i * ppq, 0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm))))
    for n in notas:
        tick = int(round(n["batida"] * ppq))
        vel = int(30 + 97 * n["forca"])
        eventos.append((tick, 1, mido.Message("note_on", channel=9, note=n["nota"], velocity=vel)))
        eventos.append((tick + ppq // 8, 2, mido.Message("note_off", channel=9, note=n["nota"], velocity=0)))
    eventos.sort(key=lambda e: (e[0], e[1]))
    agora = 0
    for tick, _, msg in eventos:
        msg.time = tick - agora
        agora = tick
        trk.append(msg)
    try:
        mid.save(str(destino))
    except PermissionError:
        alt = Path(destino).with_name(Path(destino).stem + "_novo.mid")
        mid.save(str(alt))
        print(f"  ! {destino} está aberto em outro programa; salvei em {alt}")


# tom agudo, médio, surdo (General MIDI)
TONS = [("tom_agudo", 50), ("tom_medio", 47), ("surdo", 43)]


def altura_ataque(y, t, janela=0.09):
    """Frequência fundamental aproximada de um ataque de tom (pico do espectro em 50-500 Hz)."""
    i = int(t * SR); trecho = y[i + int(0.01 * SR): i + int(janela * SR)]
    if len(trecho) < 512:
        return None
    esp = np.abs(np.fft.rfft(trecho * np.hanning(len(trecho)), n=16384))
    f = np.fft.rfftfreq(16384, 1 / SR)
    faixa = (f >= 50) & (f <= 500)
    return float(f[faixa][np.argmax(esp[faixa])])


def separar_tons(y, ataques_tom):
    """Agrupa os ataques de tom por altura (log-frequência) em até 3 grupos."""
    alturas = [(t, fo, altura_ataque(y, t)) for t, fo in ataques_tom]
    alturas = [a for a in alturas if a[2]]
    if not alturas:
        return []
    lf = np.log2([a[2] for a in alturas])
    # escolhe o número de grupos (1..3) que separa bem; grupos precisam distar >= 2 semitons
    melhor = (np.zeros(len(lf), int), np.array([lf.mean()]))
    for k in (2, 3):
        if len(lf) < k * 3:
            break
        c = np.quantile(lf, np.linspace(0.15, 0.85, k))
        for _ in range(30):
            rot = np.argmin(np.abs(lf[:, None] - c[None]), axis=1)
            c = np.array([lf[rot == j].mean() if np.any(rot == j) else c[j] for j in range(k)])
        if np.min(np.diff(np.sort(c))) >= 2 / 12 and min(np.bincount(rot, minlength=k)) >= 2:
            melhor = (rot, c)
    rot, c = melhor
    ordem = np.argsort(-c)                         # mais agudo primeiro
    k = len(c)
    nomes = {1: [TONS[1]], 2: [TONS[0], TONS[2]], 3: TONS}[k]
    mapa = {int(g): nomes[i] for i, g in enumerate(ordem)}
    print("  tons: " + ", ".join(f"{mapa[int(g)][0]} ~{2 ** c[g]:.0f}Hz" for g in ordem))
    return [(mapa[int(r)][0], mapa[int(r)][1], t, fo) for (t, fo, _), r in zip(alturas, rot)]


MAOS_PELE = ("snare", "tom")          # peças onde flam faz sentido


def limpar_ataques(ataques, janela=0.035):
    """1) vazamento hh<->ride: o mais fraco some se cair junto (<25 ms) e for < 60% do outro
       2) flam: batida fraca seguida (15-45 ms) por forte na mesma peça de pele -> vira 1 nota com flam
       3) alinhamento: ataques de peças diferentes a < 35 ms viram um acorde (tempo do mais forte)."""
    at = sorted(([p, n, t, f, False] for p, n, t, f in ataques), key=lambda a: a[2])
    vazou = set()
    cond = [i for i, a in enumerate(at) if a[0].startswith(("hh", "ride"))]
    for x, i in enumerate(cond):
        for j in cond[x + 1:]:
            if at[j][2] - at[i][2] > 0.025:
                break
            if at[i][0][:2] != at[j][0][:2]:            # um é hh e o outro ride
                fraco, forte = (i, j) if at[i][3] < at[j][3] else (j, i)
                if at[fraco][3] < 0.6 * at[forte][3]:
                    vazou.add(fraco)
    at = [a for k, a in enumerate(at) if k not in vazou]

    flams, sai = 0, set()
    for i, a in enumerate(at):
        if not a[0].startswith(MAOS_PELE):
            continue
        for j in range(i + 1, len(at)):
            b = at[j]
            if b[2] - a[2] > 0.045:
                break
            if b[0].startswith(MAOS_PELE) and b[2] - a[2] >= 0.012 and a[3] < 0.75 * b[3]:
                b[4] = True; sai.add(i); flams += 1
                break
    at = [a for k, a in enumerate(at) if k not in sai]

    # alinhamento em acordes
    i = 0
    while i < len(at):
        j = i
        while j + 1 < len(at) and at[j + 1][2] - at[i][2] < janela:
            j += 1
        if j > i:
            grupo = at[i:j + 1]
            ref = max(grupo, key=lambda a: a[3] * (1.5 if a[0] in ("kick", "snare") else 1))[2]
            for a in grupo:
                a[2] = ref
        i = j + 1
    # regra física: 2 mãos -> no máximo 2 peças de mão no mesmo instante
    PES = ("kick",)
    impossiveis = 0
    por_t = {}
    for k, a in enumerate(at):
        if not a[0].startswith(PES):
            por_t.setdefault(round(a[2], 4), []).append(k)
    tirar = set()
    for ks in por_t.values():
        if len(ks) > 2:
            pri = sorted(ks, key=lambda k: -(at[k][3] * (1.5 if at[k][0] == "snare" else 1)))
            tirar.update(pri[2:]); impossiveis += len(pri) - 2
    # 1 pé no bumbo: duas batidas a < 60 ms não acontecem (exceto pedal duplo, raro)
    ult = None
    for k, a in enumerate(at):
        if a[0] == "kick":
            if ult is not None and a[2] - at[ult][2] < 0.06:
                tirar.add(k if a[3] < at[ult][3] else ult); impossiveis += 1
            ult = k
    at = [a for k, a in enumerate(at) if k not in tirar]
    print(f"  limpeza: {len(vazou)} vazamentos hh/ride, {flams} flams, {impossiveis} notas fisicamente impossíveis")
    return [(p, n, t, f) for p, n, t, f, _ in at], {round(t, 4) for p, n, t, f, fl in at if fl}


def regras_pratos(notas, kit):
    """Regras de como pratos são tocados.
    - crash: acompanha bumbo/caixa (ou é muito forte); não se repete a < 0,4 s
    - condução: num compasso o baterista conduz num prato só; a minoria vira a maioria."""
    from collections import Counter, defaultdict
    apoio = defaultdict(set)
    for n in notas:
        if n["peca"] in ("kick", "snare"):
            apoio[n["batida"]].add(n["peca"])
    # crash tocado como condução: >= 4 batidas no compasso em espaçamento regular
    from collections import defaultdict as _dd
    crash_comp = _dd(list)
    for n in notas:
        if n["peca"].startswith("crash"):
            crash_comp[int(n["batida"] // 4)].append(n["batida"])
    def regular(bs):
        if len(bs) < 4:
            return False
        d = np.diff(sorted(bs))
        return np.median(d) in (0.5, 1.0) and np.mean(np.isclose(d, np.median(d))) >= 0.6
    conducao_crash = {c for c, bs in crash_comp.items() if regular(bs)}
    saem, crashes, ult_t = set(), 0, -9
    for k, n in enumerate(notas):
        if not n["peca"].startswith("crash"):
            continue
        if int(n["batida"] // 4) in conducao_crash:
            continue
        ok = bool(apoio.get(n["batida"])) or n["forca"] >= 0.8
        if ok and n["tempo"] - ult_t >= 0.4:
            ult_t = n["tempo"]
        else:
            saem.add(k); crashes += 1
    notas = [n for k, n in enumerate(notas) if k not in saem]

    por = defaultdict(list)
    for n in notas:
        if n["peca"].startswith(("hh", "ride")):
            por[int(n["batida"] // 4)].append(n)
    trocas = 0
    for lista in por.values():
        c = Counter("hh" if n["peca"].startswith("hh") else "ride" for n in lista)
        if c["hh"] >= 3 and c["ride"] >= 3 or (c["hh"] and c["ride"]):
            maior = max(c, key=c.get)
            if c[maior] / sum(c.values()) >= 0.6:
                alvo = "hh_fechado" if maior == "hh" else "ride"
                for n in lista:
                    if not n["peca"].startswith(maior) and n["peca"] != "ride_cupula" and n["peca"] != "hh_aberto":
                        n["peca"] = alvo; n["nota"] = kit.get(alvo, {}).get("nota", n["nota"]); trocas += 1
    # remove duplicatas (mesma peça, mesma posição) criadas pela troca
    vistos, unicas = set(), []
    for n in notas:
        if (n["peca"], n["batida"]) not in vistos:
            vistos.add((n["peca"], n["batida"])); unicas.append(n)
    # função: condução (parte de um padrão regular no compasso) ou ataque (isolada, com apoio/acento)
    por_peca_comp = _dd(list)
    for n in unicas:
        if n["peca"].startswith(("hh", "ride", "crash")):
            por_peca_comp[(n["peca"][:2], int(n["batida"] // 4))].append(n)
    resumo = Counter()
    for (fam, c), lista in por_peca_comp.items():
        reg = len(lista) >= 4 and regular([n["batida"] for n in lista]) or (fam in ("hh", "ri") and len(lista) >= 4)
        for n in lista:
            n["funcao"] = "conducao" if reg else "ataque"
        if reg:
            resumo[{"hh": "chimbal", "ri": "ride", "cr": "crash"}[fam]] += 1
    print(f"  pratos: {crashes} crashes sem apoio removidos, {trocas} batidas de condução unificadas")
    print("  condução por compasso: " + ", ".join(f"{k} {v}" for k, v in resumo.most_common()))
    regras_pratos.resumo = dict(resumo)
    return unicas


# divisões possíveis de um tempo e o "custo" de usá-las (prefere a mais simples)
DIVISOES = {4: 0.000, 3: 0.006, 6: 0.010, 8: 0.012}


def montar_notas(ataques, grade):
    """Quantiza tempo a tempo: cada tempo escolhe a divisão (4=semicolcheia, 3=tercina,
    6=sextina, 8=fusa) que encaixa melhor os ataques, penalizando divisões complexas."""
    grade = np.asarray(grade)
    por_tempo = {}
    for peca, nota, t, forca in ataques:
        i = int(np.clip(np.searchsorted(grade, t) - 1, 0, len(grade) - 2))
        ibi = grade[i + 1] - grade[i]
        frac = (t - grade[i]) / ibi
        if frac > 0.97:                     # pertence ao próximo tempo
            i, frac = min(i + 1, len(grade) - 2), frac - 1
            ibi = grade[i + 1] - grade[i]
        por_tempo.setdefault(i, []).append((peca, nota, t, forca, frac, ibi))
    notas, vistos = [], set()
    for i, lista in por_tempo.items():
        ibi = lista[0][5]
        pesos = np.array([max(x[3], 0.2) for x in lista])
        fr = np.array([x[4] for x in lista])
        custo = lambda d: np.sum(pesos * np.abs(fr - np.round(fr * d) / d)) * ibi / pesos.sum() + DIVISOES[d]
        melhor = min(DIVISOES, key=custo)
        # fusa/sextina só com evidência: >= 2 notas em posições que a semicolcheia não representa
        while melhor in (8, 6):
            pos = np.round(fr * melhor).astype(int) % melhor
            # fusa: posições ímpares de 8; sextina: posições ímpares de 6 exceto a 3 (= colcheia)
            proprias = np.sum(pos % 2 == 1) if melhor == 8 else np.sum((pos % 2 == 1) & (pos != 3))
            if proprias >= 2:
                break
            melhor = min((d for d in DIVISOES if d < melhor and d != 6 or d == 4), key=custo)
        for peca, nota, t, forca, frac, _ in lista:
            b = round(i + round(frac * melhor) / melhor, 4)
            if (nota, b) in vistos:
                continue
            vistos.add((nota, b))
            notas.append({"peca": peca, "nota": nota, "tempo": round(t, 4), "batida": b,
                          "forca": round(forca, 3), "div": melhor})
    notas.sort(key=lambda n: (n["batida"], n["nota"]))
    return notas


def pontuar(notas):
    """Quão "musical" é a grade: repetição entre compassos + backbeat (caixa no 2 e 4)."""
    bars = {}
    for n in notas:
        if n["forca"] < 0.3:
            continue
        c = int(n["batida"] // 4)
        bars.setdefault(c, set()).add((n["peca"], int(round((n["batida"] % 4) * 4)) % 16))
    chaves = sorted(bars)
    if len(chaves) < 4:
        return 0.0, 0.0
    rep = []
    for i, c in enumerate(chaves):
        viz = [bars[k] for k in chaves[max(0, i - 8):i + 9] if k != c]
        rep.append(max(len(bars[c] & v) / max(1, len(bars[c] | v)) for v in viz))
    sn = [int(round((n["batida"] % 4) * 4)) % 16 for n in notas if n["peca"] == "snare" and n["forca"] >= 0.3]
    kk = [int(round((n["batida"] % 4) * 4)) % 16 for n in notas if n["peca"] == "kick" and n["forca"] >= 0.3]
    back = (sum(x in (4, 12) for x in sn) - sum(x in (0, 8) for x in sn)) / max(1, len(sn))
    um = sum(x == 0 for x in kk) / max(1, len(kk))
    return float(np.mean(rep)), float(back + um)


def escolher_grade(ataques, grade):
    """Testa tempo normal / metade / dobro e as 4 posições do tempo 1. Fica com a mais musical."""
    meio = (grade[:-1] + grade[1:]) / 2
    dobro_grade = np.sort(np.concatenate([grade, meio]))
    bpm0 = 60.0 / np.median(np.diff(grade))
    candidatas = {"normal": grade}
    if bpm0 > 135:   # provável tempo dobrado
        candidatas.update({"metade(a)": grade[0::2], "metade(b)": grade[1::2]})
    if bpm0 < 70:    # provável tempo pela metade
        candidatas["dobro"] = dobro_grade
    melhor = None
    for nome, g in candidatas.items():
        for off in range(4):
            # em vez de descartar batidas, adiciona batidas antes para o tempo 1 cair no lugar certo
            passo = g[1] - g[0]
            extra = (4 - off) % 4
            gg = np.concatenate([g[0] - passo * np.arange(extra, 0, -1), g]) if extra else g
            notas = montar_notas(ataques, gg)
            rep, back = pontuar(notas)
            # quanto os ataques ficam longe da grade (grade errada = notas não encaixam)
            gi = np.array(gg)
            erro = []
            for n in notas:
                i = int(np.clip(np.floor(n["batida"]), 0, len(gi) - 2))
                erro.append(abs(n["tempo"] - (gi[i] + (n["batida"] - i) * (gi[i + 1] - gi[i]))))
            fora = float(np.mean(np.array(erro) > 0.03)) if erro else 1.0
            score = rep + 0.35 * back - 1.5 * fora
            if melhor is None or score > melhor[0]:
                melhor = (score, nome, off, gg, notas, rep, back)
    return melhor


def evidencia_fase(notas, n_compassos):
    """Para cada compasso e cada deslocamento o (0..3 tempos), quão bem a caixa cai no 2/4
    e o bumbo no 1 se o tempo 1 estivesse o tempos depois."""
    ev = np.zeros((n_compassos, 4))
    for n in notas:
        b = n["batida"]
        if abs(b - round(b)) > 0.01:
            continue                       # só notas na cabeça do tempo
        c, tempo = int(b // 4), int(round(b)) % 4
        if c >= n_compassos:
            continue
        w = n["forca"]
        for o in range(4):
            t = (tempo - o) % 4            # posição do tempo se deslocado por o
            if n["peca"] == "snare":
                ev[c, o] += w if t in (1, 3) else -w
            elif n["peca"] == "kick":
                ev[c, o] += 0.5 * w if t == 0 else (-0.3 * w if t in (1, 3) else 0)
    return ev


def viterbi(ev, troca=3.0):
    n = len(ev)
    custo = ev[0].copy(); volta = np.zeros((n, 4), int)
    for i in range(1, n):
        novo = np.empty(4)
        for o in range(4):
            cand = custo - troca * (np.arange(4) != o)
            volta[i, o] = int(np.argmax(cand)); novo[o] = cand.max() + ev[i, o]
        custo = novo
    caminho = [int(np.argmax(custo))]
    for i in range(n - 1, 0, -1):
        caminho.append(volta[i, caminho[-1]])
    return caminho[::-1]


def corrigir_fase(ataques, grade):
    """Acha trechos onde o beat tracker pulou/inseriu um tempo e conserta a grade ali."""
    notas = montar_notas(ataques, grade)
    nc = int(len(grade) // 4) + 1
    caminho = viterbi(evidencia_fase(notas, nc))
    grade = list(grade)
    ajustes = []
    # percorre de trás para frente para os índices anteriores continuarem válidos
    for c in range(len(caminho) - 1, 0, -1):
        d = (caminho[c] - caminho[c - 1]) % 4
        if d == 0:
            continue
        ini, fim = max(1, (c - 1) * 4), min(len(grade) - 1, c * 4 + 4)
        ibi = np.diff(grade[ini - 1:fim + 1])
        if d == 3:   # um tempo a mais: remove a batida que deixa o intervalo mais regular
            med = np.median(np.diff(grade[max(0, ini - 16):fim + 16]))
            k = min(range(ini, fim), key=lambda j: abs((grade[j + 1] - grade[j - 1]) - med))
            del grade[k]
            ajustes.append((c, "-1 tempo"))
        else:        # faltou d tempos: divide os maiores intervalos
            for _ in range(d):
                seg = range(ini, min(fim + 1, len(grade)))
                j = max(seg, key=lambda j: grade[j] - grade[j - 1])
                grade.insert(j, (grade[j] + grade[j - 1]) / 2)
            ajustes.append((c, f"+{d} tempo"))
    return np.array(grade), ajustes[::-1]


def refinar_grade(ataques, grade, iteracoes=4):
    """Puxa cada batida da grade para onde o baterista realmente tocou.
    Para cada tempo, mede o desvio mediano dos ataques fortes em relação à posição quantizada
    e desloca a batida; os desvios são suavizados para não seguir ruído."""
    g = np.array(grade, float)
    fortes = np.array(sorted(t for p, _, t, f in ataques if f >= 0.3 and p in ("kick", "snare", "hh_fechado", "hh_aberto", "ride")))
    for _ in range(iteracoes):
        desvio = np.zeros(len(g))
        for i in range(len(g)):
            ibi = (g[min(i + 1, len(g) - 1)] - g[max(i - 1, 0)]) / 2 or 0.5
            perto = fortes[(fortes > g[i] - 0.5 * ibi) & (fortes < g[i] + 0.5 * ibi)]
            if len(perto) == 0:
                continue
            # posição mais próxima na grade de semicolcheia ao redor da batida
            frac = (perto - g[i]) / ibi
            r = (frac - np.round(frac * 4) / 4) * ibi
            # ataques na cabeça do tempo pesam mais
            w = np.where(np.abs(np.round(frac * 4)) == 0, 3.0, 1.0)
            if w.sum() >= 2:
                desvio[i] = np.sum(r * w) / w.sum()
        # suaviza: mediana de 5 + média de 3
        from scipy.ndimage import median_filter, uniform_filter1d
        d = uniform_filter1d(median_filter(desvio, 5, mode="nearest"), 3, mode="nearest")
        ibis = np.gradient(g)
        g = g + np.clip(d, -0.12 * ibis, 0.12 * ibis)
        g = np.maximum.accumulate(g + np.arange(len(g)) * 1e-6)
    return g


def carregar_estudo(rotulo):
    """Correções opcionais (kits/<rotulo>.json). O padrão é o sistema descobrir sozinho;
    isto só existe para quando a pessoa quiser forçar algo."""
    arq = Path("kits") / f"{rotulo}.json"
    return json.loads(arq.read_text(encoding="utf-8")) if arq.exists() else {}


def aplicar_estudo(estudo, ataques, kit, trilhas):
    """Ordem: remover -> juntar -> renomear."""
    if not estudo:
        return ataques
    at = [list(a) for a in ataques]
    remover = set(estudo.get("remover", []))
    at = [a for a in at if a[0] not in remover]
    for a in at:
        a[0] = estudo.get("juntar", {}).get(a[0], a[0])
        a[0] = estudo.get("renomear", {}).get(a[0], a[0])
    for a in at:
        if a[0] in kitmod.GM:
            nota, pos, x, _ = kitmod.GM[a[0]]
            a[1] = nota; kit[a[0]] = {"nota": nota, "y": pos, "x": x}
    usados = {a[0] for a in at}
    for k in list(kit):
        if k not in usados:
            del kit[k]
    print(f"  correções manuais aplicadas: {', '.join(k for k in estudo if estudo[k])}")
    return [tuple(a) for a in at]


def processar(nome, origem="melhor"):
    base = Path("separado") / origem / nome
    rotulo = nome + ("_direto" if origem == "direto" else "")
    estudo = carregar_estudo(rotulo)
    if estudo.get("tons"):
        kitmod.TONS_FORCADOS = int(estudo["tons"])
    print(f"\n=== {nome} ===")
    drums = carregar_mono(base / "drums.wav")
    tempo, grade = detectar_batidas(drums)
    print(f"  beat tracker: BPM ~ {tempo:.1f}")

    ataques, kit, perfis, trilhas = [], {}, [], {}
    for peca, (nota, limiar, dist) in PECAS.items():
        arq = base / "bateria" / f"{peca}.wav"
        if not arq.exists():
            continue
        y = carregar_mono(arq)
        trilhas[peca] = y
        # caixa: ouve mais fundo para achar ghost notes; as fracas são conferidas depois pelo perfil
        det = detectar_ataques(y, LIMIAR_GHOST if peca == "snare" else limiar, dist)
        if peca in kitmod.REGRAS:
            rot, perfil = kitmod.agrupar(peca, y, det)
            perfis.append(perfil)
            for nome_p, nota_p, t, f, pos, x in rot:
                ataques.append((nome_p, nota_p, t, f))
                kit[nome_p] = {"nota": int(nota_p), "y": int(pos), "x": bool(x)}
        else:
            ataques += [(peca, nota, t, f) for t, f in det]
            n_, pos, x, _ = kitmod.GM[peca]
            kit[peca] = {"nota": nota, "y": pos, "x": x}

    ataques = aplicar_estudo(estudo, ataques, kit, trilhas)
    ataques, tempos_flam = limpar_ataques(ataques)
    # estuda a bateria desta música e confere cada batida contra o estudo (automático)
    import perfil
    modelos, perfil_info = perfil.aprender(drums, ataques)
    ataques, est = perfil.conferir(drums, ataques, modelos, {k: v["nota"] for k, v in kit.items()},
                                   fracas={"snare": PECAS["snare"][1]})
    tempos_ghost = est.get("ghost_tempos", set())
    print(f"  perfil: {len(modelos)} peças estudadas, {est['trocas']} batidas trocadas de peça, {est['ecos']} ecos removidos, "
          f"caixa fraca: {est['fracas_ok']} confirmadas / {est['fracas_fora']} descartadas")
    score, tipo, off, grade, notas, rep, back = escolher_grade(ataques, grade)
    grade, ajustes = corrigir_fase(ataques, grade)
    grade = refinar_grade(ataques, grade)
    notas = montar_notas(ataques, grade)
    if ajustes:
        notas = montar_notas(ataques, grade)
        rep, back = pontuar(notas)
        print(f"  fase corrigida em {len(ajustes)} pontos: " +
              ", ".join(f"c{c+1} {a}" for c, a in ajustes[:12]) + (" ..." if len(ajustes) > 12 else ""))
    bpm = 60.0 / np.median(np.diff(grade))
    print(f"  grade escolhida: {tipo}, tempo 1 deslocado {off} -> BPM ~ {bpm:.1f} "
          f"(repetição {rep:.2f}, backbeat {back:.2f})")
    notas = regras_pratos(notas, kit)
    # o backbeat (caixa no 2 e 4) não distingue tempo 1 de tempo 3; o crash distingue:
    # crash marca começo de frase (tempo 1) ou antecipação ("e" do 4)
    def pontos_inicio(ns, desloc):
        sc = 0.0
        for n in ns:
            pos = ((n["batida"] + desloc) % 4)
            if n["peca"].startswith("crash"):
                sc += 1.0 if abs(pos) < 0.01 else (0.5 if abs(pos - 3.5) < 0.01 else 0)
            elif n["peca"] == "kick" and abs(pos) < 0.01:
                sc += 0.05
        return sc
    n_crash = sum(n["peca"].startswith("crash") for n in notas)
    s0, s2 = pontos_inicio(notas, 0), pontos_inicio(notas, 2)
    if n_crash >= 10 and s2 > 1.5 * s0:
        passo = grade[1] - grade[0]
        grade = np.concatenate([[grade[0] - 2 * passo, grade[0] - passo], grade])
        notas = regras_pratos(montar_notas(ataques, grade), kit)
        print(f"  tempo 1 movido 2 tempos pelos crashes (evidência {s2:.1f} vs {s0:.1f})")
    for n in notas:
        if n["tempo"] in tempos_flam and n["peca"].startswith(MAOS_PELE):
            n["flam"] = True
    por_peca = {}
    for n in notas:
        if n.get("tempo") is not None:
            por_peca.setdefault(n["peca"], []).append(n)
    for peca, lista in por_peca.items():
        y = trilhas.get(kitmod.TRILHA_DA_PECA(peca))
        if y is None:
            continue
        lista.sort(key=lambda n: n["tempo"])
        for i, n in enumerate(lista):
            prox = lista[i + 1]["tempo"] if i + 1 < len(lista) else n["tempo"] + 1
            c = kitmod.caracteristicas(y, n["tempo"], prox - n["tempo"])
            if c:
                n["som"] = [round(c["altura"], 2), round(c["brilho"], 2), round(c["decaimento"], 3)]
    for n in notas:
        if n["peca"] == "snare" and round(n["tempo"], 3) in tempos_ghost:
            n["ghost"] = True
    import variacoes
    achados = variacoes.descobrir(notas, kit)
    # ghost note fica DENTRO do tempo: perto de uma subdivisão (até 20% de semicolcheia, mín. 18 ms)
    g_arr = np.asarray(grade); fora_tempo = 0; ficam = []
    for n in notas:
        if n.get("ghost") and n.get("tempo") is not None:
            i = int(np.clip(np.floor(n["batida"]), 0, len(g_arr) - 2)); ibi = g_arr[i + 1] - g_arr[i]
            erro = abs(n["tempo"] - (g_arr[i] + (n["batida"] - i) * ibi))
            if erro > max(0.018, 0.20 * ibi / 4):
                fora_tempo += 1
                continue
        ficam.append(n)
    notas = ficam
    print(f"  ghost notes: {sum(1 for n in notas if n.get('ghost'))} no tempo, {fora_tempo} descartadas fora do tempo")
    for a in achados:
        if a["aceita"]:
            print(f"  variação descoberta: {a['peca']} -> {a['variacao']} ({a['batidas']} batidas; "
                  f"alternância {a['alternancia']}, posição {a['posicao_diferente']})")
    print("  kit: " + kitmod.descrever(perfis))
    for peca in sorted(kit, key=lambda k: kit[k]["y"]):
        print(f"  {peca:12s} {sum(n['peca'] == peca for n in notas):5d} notas")

    saida = Path("partituras"); saida.mkdir(exist_ok=True)
    rot = rotulo
    mix = next((str(p).replace("\\", "/") for p in Path("musicas").glob(f"{nome}.*")), None)
    gerar_midi(notas, grade, saida / f"{rot}_bateria.mid")
    (saida / f"{rot}_bateria.json").write_text(json.dumps(
        {"musica": rot, "audio_drums": f"separado/{origem}/{nome}/drums.wav", "audio_mix": mix, "bpm": round(float(bpm), 2), "grade": [round(float(g), 4) for g in grade],
         "kit": kit, "kit_descricao": kitmod.descrever(perfis), "perfil": perfil_info,
         "conducao": getattr(regras_pratos, "resumo", {}), "variacoes": achados,
         "notas": notas}, ensure_ascii=False), encoding="utf-8")
    print(f"  -> partituras/{rot}_bateria.mid / .json")


if __name__ == "__main__":
    args = sys.argv[1:]
    origem = "melhor"
    if args and args[0] == "--direto":
        origem, args = "direto", args[1:]
    if "--tons" in args:                      # --tons N: número de tons informado pelo usuário
        i = args.index("--tons"); kitmod.TONS_FORCADOS = int(args[i + 1]); del args[i:i + 2]
    for n in args or [p.name for p in Path("separado", origem).iterdir() if p.is_dir()]:
        processar(n, origem)
