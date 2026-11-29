"""Mede a qualidade da grade: distância (ms) entre cada ataque real e a posição quantizada."""
import json, sys
import numpy as np

def tempo_de(b, g):
    i = int(np.clip(np.floor(b), 0, len(g) - 2)); return g[i] + (b - i) * (g[i + 1] - g[i])

def medir(nome):
    d = json.load(open(f"partituras/{nome}_bateria.json", encoding="utf-8"))
    g = np.array(d["grade"])
    err = [abs(n["tempo"] - tempo_de(n["batida"], g)) * 1000 for n in d["notas"] if n.get("tempo") is not None and n["forca"] >= 0.3]
    err = np.array(err)
    from collections import Counter
    div = Counter(n.get("div", 4) for n in d["notas"])
    trc = 1 - div[4] / len(d["notas"])
    return f"{nome:18s} erro mediano {np.median(err):5.1f} ms | >30ms: {np.mean(err > 30) * 100:4.1f}% | fora de semicolcheia {trc * 100:4.1f}% {dict(div)}"

for n in sys.argv[1:] or ["keep", "rewrite", "tributo_direto", "vitorioso_direto"]:
    print(medir(n))
