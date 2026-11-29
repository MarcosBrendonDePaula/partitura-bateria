"""Descobre sozinho as variações de cada peça, usando SOM + RITMO.

Para cada peça (caixa, chimbal, ride, crash, bumbo):
  1. agrupa as batidas pelo som (altura, brilho, duração) -> variações candidatas
  2. só aceita uma variação se o RITMO confirmar que ela é tocada de outro jeito:
       - alternância rápida entre as duas (duas fontes/técnicas), ou
       - posição no compasso diferente (ex.: ghost notes nos contratempos fracos)
     e se a diferença de som NÃO for só efeito da força da batida
  3. dá nome pela característica (ghost, aro, cúpula, splash, china...)
"""
import numpy as np
from collections import Counter
from sklearn.mixture import GaussianMixture

import kit as kitmod

APLICAVEL = ("snare", "hh_fechado", "ride", "crash1", "kick")


def slot16(b):
    return int(round((b % 4) * 4)) % 16


def divergencia(a, b):
    """Jensen-Shannon entre as distribuições de posição (16 posições do compasso)."""
    p = np.bincount(a, minlength=16) + 0.5; q = np.bincount(b, minlength=16) + 0.5
    p, q = p / p.sum(), q / q.sum(); m = (p + q) / 2
    kl = lambda x, y: np.sum(x * np.log2(x / y))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def alternancia(notas_ord, rot, a, b, janela=0.30):
    trans = envolv = 0
    for i in range(len(notas_ord) - 1):
        if notas_ord[i + 1]["tempo"] - notas_ord[i]["tempo"] > janela:
            continue
        par = {rot[i], rot[i + 1]}
        if par & {a, b}:
            envolv += 1
            trans += par == {a, b}
    return trans / envolv if envolv else 0.0


def nomear(peca, grupo, resto, pos_g, pos_r):
    """Nome da variação pela característica do som e do lugar no ritmo."""
    forca = grupo["forca"] - resto["forca"]
    brilho = grupo["som"][1] - resto["som"][1]
    dur = grupo["som"][2] - resto["som"][2]
    fortes = lambda pos: np.mean([p % 4 == 0 for p in pos])          # cabeça de tempo
    if peca == "snare":
        if forca < -0.2 and fortes(pos_g) < fortes(pos_r):
            return "ghost"                       # fraca e fora dos tempos -> ghost note (mesma peça)
        if brilho > 1.5 and forca > 0:
            return "caixa_aro"
        if dur < -0.3 and forca < 0:
            return "caixa_cross"
    if peca.startswith("ride") and brilho > 1.0:
        return "ride_cupula"
    if peca.startswith("crash"):
        if dur < -0.3 and brilho > 0.5:
            return "splash"
        if dur < -0.3:
            return "china"
        return "crash2"
    if peca.startswith("hh") and dur > 0.3:
        return "hh_aberto"
    return None


def descobrir(notas, kit):
    achados = []
    for peca in APLICAVEL:
        dela = sorted((n for n in notas if n["peca"] == peca and n.get("som") and n.get("tempo") is not None),
                      key=lambda n: n["tempo"])
        if len(dela) < 24:
            continue
        X = np.array([n["som"] for n in dela], float)
        F = np.array([n["forca"] for n in dela])
        Xn = (X - X.mean(0)) / (X.std(0) + 1e-9)
        melhor, bic_min = None, None
        for k in (1, 2, 3):
            gm = GaussianMixture(k, covariance_type="full", n_init=3, random_state=0).fit(Xn)
            bic = gm.bic(Xn)
            if bic_min is None or bic < bic_min - 10:
                melhor, bic_min = gm, bic
        if melhor.n_components == 1:
            continue
        rot = melhor.predict(Xn)
        principal = Counter(rot).most_common(1)[0][0]
        pos = np.array([slot16(n["batida"]) for n in dela])
        for g in set(rot) - {principal}:
            m, r = rot == g, rot == principal
            if m.sum() < max(6, 0.04 * len(dela)):
                continue
            # a diferença é só força? (o som acompanha a força -> mesma batida mais forte/fraca)
            dif = Xn[m].mean(0) - Xn[r].mean(0)
            eixo = int(np.argmax(np.abs(dif)))
            corr = abs(np.corrcoef(Xn[:, eixo], F)[0, 1]) if np.std(F) > 0 else 0
            so_forca = corr > 0.35 or abs(F[m].mean() - F[r].mean()) > 0.25 and corr > 0.2
            alt = alternancia(dela, rot, g, principal)
            # alternância esperada se os rótulos fossem sorteados (o groove já alterna sozinho)
            pg, pr = m.mean(), r.mean()
            acaso = 2 * pg * pr / (pg + pr) ** 2
            div = divergencia(pos[m], pos[r])
            confirmado = (div >= 0.15 or (alt >= 1.5 * acaso and alt >= 0.3)) and not so_forca
            nome = nomear(peca,
                          {"forca": F[m].mean(), "som": X[m].mean(0)},
                          {"forca": F[r].mean(), "som": X[r].mean(0)},
                          pos[m], pos[r]) if confirmado else None
            achados.append({"peca": peca, "variacao": nome or "(igual)", "batidas": int(m.sum()),
                            "alternancia": round(alt, 2), "posicao_diferente": round(float(div), 2),
                            "so_forca": bool(so_forca), "aceita": bool(nome)})
            # peças "de efeito" são minoria: chimbal aberto, cúpula, splash, china
            if nome in ("hh_aberto", "ride_cupula", "splash", "china") and m.mean() > 0.25:
                achados[-1]["aceita"] = False; achados[-1]["variacao"] += " (rejeitada: comum demais)"
                nome = None
            if not nome:
                continue
            for n, sel in zip(dela, m):
                if not sel:
                    continue
                if nome == "ghost":
                    n["ghost"] = True          # (a checagem de tempo é feita depois, em transcrever)
                else:
                    n["peca"] = nome
                    nota, ypos, x, _ = kitmod.GM[nome]
                    n["nota"] = nota
                    kit[nome] = {"nota": nota, "y": ypos, "x": x}
    return achados
