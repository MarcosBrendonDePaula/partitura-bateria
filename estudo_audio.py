"""Gera os clipes de áudio do painel "Estudar ritmos".

Para cada ritmo (groove) e virada encontrados por padroes.py, e para cada passo do estudo
(só bumbo -> + caixa -> + condução -> + tons/pratos -> + ghost notes), mistura as faixas
separadas dessas peças e salva um clipe curto que a página toca em loop.

O loop não tem corte: o clipe começa 50 ms antes do tempo 1 e termina 50 ms antes do
próximo tempo 1; os primeiros 40 ms são misturados (crossfade) com o som que vem logo
depois do fim, então a volta soa como a música seguindo.

  python estudo_audio.py keep tributo_direto ...
Saída: partituras/estudo/<rotulo>/*.ogg e os campos "passos"/"audio" no JSON _limpo.
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
ANTES = 0.05        # o clipe começa este tanto antes do tempo 1
CROSS = 0.04        # duração do crossfade da emenda
TRILHAS = ("kick", "snare", "hh", "ride", "crash", "toms")
NOME = {"kick": "bumbo", "snare": "caixa", "hh": "chimbal", "ride": "ride", "crash": "pratos de ataque", "toms": "tons"}
ETAPAS = (("kick",), ("snare",), ("hh", "ride"), ("toms", "crash"))


def trilha(p):
    if p == "kick": return "kick"
    if p.startswith(("snare", "caixa", "ghost")): return "snare"
    if p.startswith("hh"): return "hh"
    if p.startswith("ride"): return "ride"
    if p.startswith(("crash", "splash", "china")): return "crash"
    return "toms"


def passos_de(notas):
    tem = {trilha(n["peca"]) for n in notas}
    passos, acc = [], []
    for e in ETAPAS:
        novo = [t for t in e if t in tem]
        if not novo:
            continue
        acc = acc + novo
        passos.append({"trilhas": list(acc), "novo": novo, "ghost": False})
    if any(n.get("ghost") for n in notas):
        passos.append({"trilhas": list(acc), "novo": [], "ghost": True})
    for i, p in enumerate(passos):
        p["nome"] = f"{i + 1}. " + ("Só " if i == 0 else "+ ") + \
            ("ghost notes" if p["ghost"] else " e ".join(NOME[t] for t in p["novo"])) + \
            ("  (completo)" if i == len(passos) - 1 and len(passos) > 1 else "")
    return passos


def carregar(arq):
    y, sr = sf.read(arq, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y


def clipe(y, a, b):
    """Trecho [a, b) em segundos, com crossfade na emenda para o loop não cortar."""
    i0, i1, L = int(a * SR), int(b * SR), int(CROSS * SR)
    y = np.pad(y, (max(0, -i0), max(0, i1 + L - len(y))))
    if i0 < 0:
        i1 -= i0; i0 = 0
    c = y[i0:i1].copy()
    rampa = np.linspace(0, 1, L, dtype=np.float32)
    c[:L] = c[:L] * rampa + y[i1:i1 + L] * (1 - rampa)
    return c


def processar(rotulo):
    arq = Path("partituras") / f"{rotulo}_bateria_limpo.json"
    dados = json.loads(arq.read_text(encoding="utf-8"))
    base = Path(dados["audio_drums"]).parent / "bateria"
    faixas = {t: carregar(base / f"{t}.wav") for t in TRILHAS if (base / f"{t}.wav").exists()}
    mix = None
    if dados.get("audio_mix") and Path(dados["audio_mix"]).exists():
        import librosa
        mix, _ = librosa.load(dados["audio_mix"], sr=SR, mono=True)
    saida = Path("partituras") / "estudo" / rotulo
    saida.mkdir(parents=True, exist_ok=True)
    for f in saida.glob("*.ogg"):
        f.unlink()

    itens = [("R" + r["letra"], r, [r["exemplo"]]) for r in dados.get("ritmos", [])]
    itens += [(f"V{i + 1}", v, v["compassos"]) for i, v in enumerate(dados.get("viradas", []))
              if len(v["compassos"]) <= 4]
    n_arq = 0
    for ident, item, comps in itens:
        a, b = item["inicio"] - ANTES, item["fim"] - ANTES
        notas = [n for n in dados["notas"] if int(n["batida"] // 4) in comps]
        passos = passos_de(notas)
        cortes = {t: clipe(y, a, b) for t, y in faixas.items()}
        pico = max((np.abs(sum(cortes[t] for t in p["trilhas"] if t in cortes)).max() for p in passos), default=1) + 1e-9
        anterior = None
        for k, p in enumerate(passos):
            if p["ghost"] and anterior:          # ghost está na mesma faixa da caixa: mesmo áudio do passo anterior
                p["audio"] = anterior; continue
            som = sum(cortes[t] for t in p["trilhas"] if t in cortes)
            nome = f"{ident}_{k + 1}.ogg"
            sf.write(saida / nome, (som / pico * 0.9).astype(np.float32), SR, format="OGG", subtype="VORBIS")
            p["audio"] = f"partituras/estudo/{rotulo}/{nome}"; anterior = p["audio"]; n_arq += 1
        item["passos"] = passos
        item["clipe_inicio"] = round(a, 4)
        if mix is not None:
            m = clipe(mix, a, b)
            sf.write(saida / f"{ident}_musica.ogg", m / (np.abs(m).max() + 1e-9) * 0.9, SR, format="OGG", subtype="VORBIS")
            item["audio_musica"] = f"partituras/estudo/{rotulo}/{ident}_musica.ogg"; n_arq += 1
    arq.write_text(json.dumps(dados, ensure_ascii=False), encoding="utf-8")
    print(f"{rotulo}: {len(itens)} ritmos/viradas, {n_arq} clipes -> {saida}")


if __name__ == "__main__":
    for r in sys.argv[1:]:
        processar(r)
