"""Gera o áudio do painel "Estudar ritmos".

Para cada ritmo (groove) e virada encontrados por padroes.py, e para cada passo do estudo
(só bumbo -> + caixa -> + condução -> + tons/pratos -> + ghost notes), mistura as faixas
separadas dessas peças num clipe que a página toca em loop pelo Web Audio (sem emenda).

Emenda: o clipe começa 50 ms antes do tempo 1 e termina 50 ms antes do próximo tempo 1;
os primeiros 40 ms são misturados (crossfade) com o som que vem logo depois do fim.

Velocidades lentas são geradas aqui, sem mudar a afinação:
  - bateria: cada batida é recortada e recolocada mais espaçada (o som da batida fica intacto)
  - música:  esticada por phase vocoder

  python estudo_audio.py keep tributo_direto ...
Saída: partituras/estudo/<rotulo>/<item>.js (áudio em base64, funciona em file://)
       e os campos "passos"/"estudo_js" no JSON _limpo.
"""
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
ANTES = 0.05        # o clipe começa este tanto antes do tempo 1
CROSS = 0.04        # duração do crossfade da emenda
VELOCIDADES = (0.5, 0.75, 0.9, 1.0)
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
    i0, i1, L = int(round(a * SR)), int(round(b * SR)), int(CROSS * SR)
    pad0 = max(0, -i0)
    y = np.pad(y, (pad0, max(0, i1 + L - len(y))))
    i0 += pad0; i1 += pad0
    c = y[i0:i1].copy()
    rampa = np.linspace(0, 1, L, dtype=np.float32)
    c[:L] = c[:L] * rampa + y[i1:i1 + L] * (1 - rampa)
    return c


def esticar_bateria(c, cortes, vel):
    """Desacelera recortando nas batidas: cada pedaço vai para (início / vel), som intacto."""
    if vel == 1.0:
        return c
    n = int(round(len(c) / vel)); out = np.zeros(n, np.float32)
    pts = sorted({0, *[int(x) for x in cortes if 0 < x < len(c)]}) + [len(c)]
    fade = int(0.004 * SR)
    for s, e in zip(pts[:-1], pts[1:]):
        pedaco = c[s:e].copy()
        if len(pedaco) > fade:
            pedaco[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        d = int(round(s / vel)); out[d:d + len(pedaco)] += pedaco[: n - d]
    return out


def ogg_b64(x):
    buf = io.BytesIO()
    x = np.clip(x, -1, 1).astype(np.float32)
    # gravar em blocos: o encoder Vorbis do libsndfile estoura a pilha com escritas grandes
    with sf.SoundFile(buf, "w", SR, 1, format="OGG", subtype="VORBIS") as f:
        for i in range(0, len(x), 4096):
            f.write(x[i:i + 4096])
    return base64.b64encode(buf.getvalue()).decode()


def processar(rotulo):
    import librosa
    arq = Path("partituras") / f"{rotulo}_bateria_limpo.json"
    dados = json.loads(arq.read_text(encoding="utf-8"))
    grade = np.asarray(dados["grade"])
    base = Path(dados["audio_drums"]).parent / "bateria"
    faixas = {t: carregar(base / f"{t}.wav") for t in TRILHAS if (base / f"{t}.wav").exists()}
    mix = None
    if dados.get("audio_mix") and Path(dados["audio_mix"]).exists():
        mix, _ = librosa.load(dados["audio_mix"], sr=SR, mono=True)
    saida = Path("partituras") / "estudo" / rotulo
    saida.mkdir(parents=True, exist_ok=True)
    for f in list(saida.glob("*.ogg")) + list(saida.glob("*.js")):
        f.unlink()

    def tempo_de(b):
        i = int(np.clip(np.floor(b), 0, len(grade) - 2))
        return grade[i] + (b - i) * (grade[i + 1] - grade[i])

    itens = [("R" + r["letra"], r, [r["exemplo"]]) for r in dados.get("ritmos", [])]
    itens += [(f"V{i + 1}", v, v["compassos"]) for i, v in enumerate(dados.get("viradas", []))
              if len(v["compassos"]) <= 4]
    total = 0
    for ident, item, comps in itens:
        a, b = item["inicio"] - ANTES, item["fim"] - ANTES
        notas = [n for n in dados["notas"] if int(n["batida"] // 4) in comps]
        passos = passos_de(notas)
        # pontos de corte para desacelerar: um pouco antes de cada batida (pega o ataque inteiro)
        tempos = sorted({round(n["tempo"] if n.get("tempo") is not None else tempo_de(n["batida"]), 3) for n in notas})
        cortes = [(t - a - 0.008) * SR for t in tempos]
        pedacos = {t: clipe(y, a, b) for t, y in faixas.items()}
        pico = max((np.abs(sum(pedacos[t] for t in p["trilhas"] if t in pedacos)).max() for p in passos), default=1) + 1e-9
        audio = {}
        m = clipe(mix, a, b) if mix is not None else None
        for vel in VELOCIDADES:
            chave = f"{vel:g}"
            lista, anterior = [], None
            for p in passos:
                if p["ghost"] and anterior is not None:      # ghost está na mesma faixa da caixa
                    lista.append(anterior); continue
                som = sum(pedacos[t] for t in p["trilhas"] if t in pedacos) / pico * 0.9
                anterior = ogg_b64(esticar_bateria(som, cortes, vel)); lista.append(anterior)
            entrada = {"passos": lista}
            if m is not None:
                mm = m if vel == 1.0 else librosa.effects.time_stretch(m, rate=vel)
                n_alvo = int(round(len(m) / vel))
                mm = np.pad(mm, (0, max(0, n_alvo - len(mm))))[:n_alvo]
                entrada["musica"] = ogg_b64(mm / (np.abs(m).max() + 1e-9) * 0.9)
            audio[chave] = entrada
        chave_js = f"{rotulo}/{ident}"
        conteudo = f"window.ESTUDO=window.ESTUDO||{{}};window.ESTUDO[{json.dumps(chave_js)}]={json.dumps(audio)};"
        (saida / f"{ident}.js").write_text(conteudo, encoding="utf-8")
        total += len(conteudo)
        item["passos"] = passos
        item["clipe_inicio"] = round(a, 4)
        item["clipe_dur"] = round((b - a), 4)
        item["estudo_js"] = f"partituras/estudo/{rotulo}/{ident}.js"
        item["estudo_chave"] = chave_js
        item["tem_musica"] = m is not None
    arq.write_text(json.dumps(dados, ensure_ascii=False), encoding="utf-8")
    print(f"{rotulo}: {len(itens)} ritmos/viradas, {total / 1e6:.1f} MB de áudio de estudo -> {saida}")


if __name__ == "__main__":
    for r in sys.argv[1:]:
        processar(r)
