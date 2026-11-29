"""Segunda opinião: compara a nossa transcrição com o modelo ADTOF (treinado só para bateria).

  python comparar_adtof.py tributo_direto            # usa separado/direto/tributo/drums.wav
  python comparar_adtof.py keep                      # usa separado/melhor/keep/drums.wav

O ADTOF só tem 5 classes: bumbo, caixa, chimbal, tons (todos juntos) e pratos (crash+ride).
Mostra, por classe, quanto os dois concordam (janela de 50 ms).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

CLASSE = {35: "bumbo", 36: "bumbo", 38: "caixa", 42: "chimbal", 47: "tons", 49: "pratos"}


def classe_nossa(peca):
    if peca == "kick": return "bumbo"
    if peca.startswith(("snare", "caixa")): return "caixa"
    if peca.startswith("hh"): return "chimbal"
    if peca.startswith(("tom", "surdo", "timbales")): return "tons"
    if peca.startswith(("ride", "crash", "splash", "china")): return "pratos"
    return None


def rodar_adtof(wav, saida):
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "True")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    from adtof.model.model import Model
    m, h = Model.modelFactory(modelName="Frame_RNN", scenario="adtofAll", fold=0)
    saida.mkdir(parents=True, exist_ok=True)
    m.predictFolder(str(wav), str(saida), **h)
    return saida / (wav.name + ".txt")


def casar(a, b, jan=0.05):
    a, b = np.sort(a), np.sort(b); usado = np.zeros(len(b), bool); ok = 0
    for t in a:
        if not len(b): break
        i = np.searchsorted(b, t)
        cand = [j for j in (i - 1, i) if 0 <= j < len(b) and not usado[j] and abs(b[j] - t) <= jan]
        if cand:
            j = min(cand, key=lambda j: abs(b[j] - t)); usado[j] = True; ok += 1
    return ok


def main(rotulo):
    nome, origem = (rotulo[:-7], "direto") if rotulo.endswith("_direto") else (rotulo, "melhor")
    wav = Path("separado") / origem / nome / "drums.wav"
    txt = Path("separado") / origem / nome / "adtof" / "drums.wav.txt"
    if not txt.exists():
        txt = rodar_adtof(wav, txt.parent)
    ref = {}
    for linha in txt.read_text().split("\n"):
        if linha.strip():
            t, n = linha.split(); c = CLASSE.get(int(n))
            if c: ref.setdefault(c, []).append(float(t))
    dados = json.loads(Path(f"partituras/{rotulo}_bateria.json").read_text(encoding="utf8"))
    nos = {}
    for n in dados["notas"]:
        c = classe_nossa(n["peca"])
        if c and n.get("tempo") is not None:
            nos.setdefault(c, []).append(n["tempo"])
    print(f"\n{rotulo}: concordância com o ADTOF (janela 50 ms)")
    print(f"{'classe':9} {'nós':>6} {'ADTOF':>6} {'iguais':>7} {'só nós':>7} {'só ADTOF':>9}  F")
    fs = []
    for c in ("bumbo", "caixa", "chimbal", "tons", "pratos"):
        a, b = nos.get(c, []), ref.get(c, [])
        k = casar(a, b)
        f = 2 * k / (len(a) + len(b)) if a or b else 1.0
        fs.append(f)
        print(f"{c:9} {len(a):6} {len(b):6} {k:7} {len(a)-k:7} {len(b)-k:9}  {f:.2f}")
    print(f"média F = {np.mean(fs):.2f}")
    return dict(zip(("bumbo", "caixa", "chimbal", "tons", "pratos"), fs))


if __name__ == "__main__":
    for r in sys.argv[1:] or ["tributo_direto", "vitorioso_direto", "keep", "rewrite"]:
        main(r)
