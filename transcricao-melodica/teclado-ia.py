"""teclado-ia.py — transcreve as faixas de teclado de uma pasta de VS para o teclado.json do site.

Uso:
    python teclado-ia.py "VS/<Título-Título-Tom-BPMbpm>"            # grava teclado.json na pasta
    python teclado-ia.py <pasta> --saida outro.json                  # grava em outro lugar (teste)
    python teclado-ia.py <pasta> --faixas Piano Rhodes               # só essas faixas

O que faz, por faixa:
  * Piano / Rhodes → modelo de piano da ByteDance (Kong et al., "High-resolution piano transcription").
  * Keys / Organ / Synth / Pad → por enquanto reaproveita as notas da análise anterior (Basic Pitch)
    e passa só pelos filtros abaixo. (Próximo passo: testar YourMT3+ nessas faixas.)
  * Filtros, medindo a força de cada nota no próprio áudio (CQT):
      - oitava/harmônico: nota 12/19/24 semitons acima, no mesmo ataque e bem mais fraca → sai;
      - eco de delay: mesma nota repetida num intervalo de delay do BPM e bem mais fraca → sai;
      - vazamento: a mesma nota soa muito mais forte em outra faixa da MT no mesmo instante → sai.
  * Encaixa inicio/fim na grade de semicolcheias de acordes.json.
  * Guarda a análise anterior em teclado-analise-<data>.json antes de gravar.

Requisitos (Python 3.12): torch (CUDA), piano_transcription_inference, librosa, soundfile, numpy.
O checkpoint do modelo de piano fica em ~/piano_transcription_inference_data/ (no Windows o pacote
tenta baixar com wget; se falhar, baixe à mão de https://zenodo.org/record/4034264).
"""
import argparse, datetime, json, os, re, shutil, sys

import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import librosa

SR_CQT = 22050
HOP = 256
MIDI_MIN, N_BINS = 21, 88
TECLADO = re.compile(r"^(piano|rhodes|keys?|organ|org[aã]o|synth|pad|wurli|ep)\b", re.I)
PIANO_MODELO = re.compile(r"^(piano|rhodes|wurli|ep)\b", re.I)


# ---------- leitura ----------
def ler_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def faixas_wav(pasta):
    d = os.path.join(pasta, "faixas")
    if not os.path.isdir(d):
        d = pasta
    return d, {os.path.splitext(f)[0]: os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith(".wav")}


# ---------- força das notas (CQT) ----------
class Forca:
    def __init__(self, wav):
        y, _ = librosa.load(wav, sr=SR_CQT, mono=True)
        c = np.abs(librosa.cqt(y, sr=SR_CQT, hop_length=HOP, fmin=librosa.midi_to_hz(MIDI_MIN),
                               n_bins=N_BINS, bins_per_octave=12))
        self.c = c
        self.y = y

    def de(self, nota, ini, fim):
        b = nota - MIDI_MIN
        if not 0 <= b < N_BINS:
            return 0.0
        i = int(ini * SR_CQT / HOP)
        j = max(i + 2, int(min(fim, ini + 0.25) * SR_CQT / HOP))  # o ataque é o que importa
        seg = self.c[b, i:j]
        return float(seg.max()) if seg.size else 0.0


# ---------- modelos ----------
_piano = None


def piano_bytedance(wav):
    global _piano
    import torch
    from piano_transcription_inference import PianoTranscription, sample_rate
    if _piano is None:
        _piano = PianoTranscription(device="cuda" if torch.cuda.is_available() else "cpu")
    audio, _ = librosa.load(wav, sr=sample_rate, mono=True)
    tmp = os.path.join(os.path.dirname(wav), ".tmp-teclado-ia.mid")
    r = _piano.transcribe(audio, tmp)
    try:
        os.remove(tmp)
    except OSError:
        pass
    return [{"inicio": float(e["onset_time"]), "fim": float(e["offset_time"]), "nota": int(e["midi_note"])}
            for e in r["est_note_events"]]


# ---------- acorde segurado (Keys / Organ / Pad / Synth) ----------
def acorde_segurado(f, grade, por_compasso, max_vozes=6, abaixo_do_pico=18.0, piso_db=-55.0, nota_min=28):
    """Lê as notas sustentadas direto do espectro, por meio compasso (ou entre ataques).

    Para pads e órgão um modelo nota-a-nota picota o som ou perde trocas de acorde; aqui
    cada trecho vira um acorde de notas longas, e notas iguais em trechos seguidos se unem.
    """
    quadro = lambda t: int(t * SR_CQT / HOP)
    db = librosa.amplitude_to_db(f.c, ref=np.percentile(f.c.max(axis=0), 99) + 1e-9)
    # ataques reais (re-ataque do acorde) encaixados na grade de semicolcheias
    on = librosa.onset.onset_detect(y=f.y, sr=SR_CQT, hop_length=HOP, units="time", backtrack=False,
                                    delta=0.2)
    cortes = {int(k) for k in range(0, len(grade), 2 * por_compasso)}  # meio compasso (semicolcheias)
    cortes |= {int(np.abs(grade - t).argmin()) for t in on}
    cortes = sorted(c for c in cortes if c < len(grade) - 1) + [len(grade) - 1]

    trechos = []
    for a, b in zip(cortes, cortes[1:]):
        ini, fim = grade[a], grade[b]
        i, j = quadro(ini) + 3, quadro(fim)  # pula o transiente do ataque
        if j - i < 3:
            continue
        perfil = np.median(db[:, i:j], axis=1)
        if perfil.max() < piso_db:  # silêncio
            trechos.append((a, b, set()))
            continue
        limiar = max(perfil.max() - abaixo_do_pico, piso_db)
        ativos = [k for k in range(nota_min - MIDI_MIN, N_BINS) if perfil[k] > limiar
                  and perfil[k] >= perfil[max(k - 1, 0)] and perfil[k] >= perfil[min(k + 1, N_BINS - 1)]]
        # harmônico: some se a fundamental 12/19/24 abaixo está ativa e mais forte
        ativos = [k for k in ativos if not any(k - h in ativos and perfil[k - h] > perfil[k] + 3 for h in (12, 19, 24))]
        ativos = sorted(ativos, key=lambda k: -perfil[k])[:max_vozes]
        trechos.append((a, b, {k + MIDI_MIN for k in ativos}))

    # une trechos seguidos com a mesma nota, a menos que haja ataque no corte
    ataques = {int(np.abs(grade - t).argmin()) for t in on}
    notas, abertas = [], {}
    for a, b, ns in trechos:
        for p in list(abertas):
            if p not in ns or a in ataques:
                notas.append({"inicio": float(grade[abertas[p]]), "fim": float(grade[a]), "nota": p})
                del abertas[p]
        for p in ns:
            abertas.setdefault(p, a)
        ultimo = b
    for p, a in abertas.items():
        notas.append({"inicio": float(grade[a]), "fim": float(grade[ultimo]), "nota": p})
    return notas


# ---------- filtros ----------
def filtro_oitava(notas, razao=0.3, tol=0.04):
    fora = set()
    for i, a in enumerate(notas):
        for j, b in enumerate(notas):
            if i != j and b["nota"] - a["nota"] in (12, 19, 24) and abs(b["inicio"] - a["inicio"]) < tol \
                    and b["forca"] < razao * a["forca"]:
                fora.add(j)
    return [n for k, n in enumerate(notas) if k not in fora], len(fora)


def filtro_delay(notas, batida, razao=0.35, tol=0.03):
    intervalos = [batida * f for f in (0.25, 0.5, 0.75, 1.0)]  # 1/16, 1/8, 1/8 pontuada, 1/4
    por_nota = {}
    for n in notas:
        por_nota.setdefault(n["nota"], []).append(n)
    fora = set()
    for lista in por_nota.values():
        lista.sort(key=lambda n: n["inicio"])
        for k, n in enumerate(lista):
            for m in lista[max(0, k - 6):k]:
                dt = n["inicio"] - m["inicio"]
                if any(abs(dt - iv) < tol for iv in intervalos) and n["forca"] < razao * m["forca"]:
                    fora.add(id(n))
                    break
    return [n for n in notas if id(n) not in fora], len(fora)


def filtro_vazamento(notas, outras, razao=10.0):
    # Só é vazamento se a nota é fraca NA PRÓPRIA faixa e muito mais forte em outra.
    # (Nota forte que outra faixa dobra — teclado dobrando o piano — fica.)
    if not outras or not notas:
        return notas, 0
    fraca = np.percentile([n["forca"] for n in notas], 25)
    fica = []
    for n in notas:
        if n["forca"] > fraca:
            fica.append(n)
            continue
        maior = max(f.de(n["nota"], n["inicio"], n["fim"]) for f in outras)
        (fica if maior < razao * max(n["forca"], 1e-9) else []).append(n)
    return fica, len(notas) - len(fica)


# ---------- grade ----------
def grade_semicolcheias(batidas, ate):
    b = list(batidas)
    passo = (b[-1] - b[0]) / max(1, len(b) - 1)
    while b[-1] < ate + passo:
        b.append(b[-1] + passo)
    g = []
    for x, y in zip(b, b[1:]):
        g += [x + (y - x) * k / 4 for k in range(4)]
    g.append(b[-1])
    return np.array(g), passo


def encaixar(notas, grade):
    out = []
    for n in notas:
        i = int(np.abs(grade - n["inicio"]).argmin())
        j = int(np.abs(grade - n["fim"]).argmin())
        j = max(j, i + 1)
        out.append({"inicio": round(float(grade[i]), 3), "fim": round(float(grade[min(j, len(grade) - 1)]), 3),
                    "nota": n["nota"]})
    # remove duplicatas criadas pelo encaixe
    vistos, unicas = set(), []
    for n in sorted(out, key=lambda n: (n["inicio"], n["nota"])):
        k = (n["inicio"], n["nota"])
        if k not in vistos:
            vistos.add(k)
            unicas.append(n)
    return unicas


def melodico(notas):
    if not notas:
        return 0.0
    ataques = {}
    for n in notas:
        ataques[n["inicio"]] = ataques.get(n["inicio"], 0) + 1
    return round(sum(v == 1 for v in ataques.values()) / len(ataques), 2)


# ---------- escolha automática ----------
HARM = [(0, 1.0), (12, .5), (19, .35), (24, .25), (28, .2), (31, .15)]


def regua(f, notas, abaixo_db=24.0):
    """F1 quadro a quadro entre as notas e os picos do espectro da faixa (0..1, maior = melhor).
    Precisão: a nota soa (é pico) naquele quadro. Cobertura: cada pico é a nota ou um harmônico
    de alguma nota tocando. Nota inventada derruba a precisão; nota faltando, a cobertura."""
    if not hasattr(f, "_picos"):
        c = f.c[:, ::2]  # ~23 ms por quadro
        db = librosa.amplitude_to_db(c, ref=np.max)
        en = c.sum(0)
        ativos = en > 0.05 * np.percentile(en, 95)
        topo = db.max(0, keepdims=True)
        viz = np.maximum(np.roll(db, 1, 0), np.roll(db, -1, 0))
        f._picos = (db >= viz) & (db > topo - abaixo_db) & ativos[None, :]
    P, nq, hop = f._picos, f._picos.shape[1], 2 * HOP
    fund = np.zeros_like(P)
    expl = np.zeros_like(P)
    for n in notas:
        i = int(n["inicio"] * SR_CQT / hop)
        j = min(nq, max(i + 1, int(n["fim"] * SR_CQT / hop)))
        b = n["nota"] - MIDI_MIN
        if i >= nq or not 0 <= b < N_BINS:
            continue
        fund[b, i:j] = True
        for h, _ in HARM:
            for d in (-1, 0, 1):  # tolerância de 1 semitom no harmônico (desafinação da série)
                bb = b + h + d if h else b
                if 0 <= bb < N_BINS:
                    expl[bb, i:j] = True
    # precisão por nota-quadro: a fundamental bate com um pico (±1 bin)
    Pviz = P | np.roll(P, 1, 0) | np.roll(P, -1, 0)
    prec = (fund & Pviz).sum() / max(1, fund.sum())
    cob = (P & expl).sum() / max(1, P.sum())
    return float(2 * prec * cob / (prec + cob + 1e-9))


def ataques_por_batida(f, batida):
    on = librosa.onset.onset_detect(y=f.y, sr=SR_CQT, hop_length=HOP, units="time", delta=0.2)
    rms = librosa.feature.rms(y=f.y, hop_length=HOP)[0]
    tocando = max(1e-9, (rms > 0.1 * np.percentile(rms, 95)).sum() * HOP / SR_CQT)
    return len(on) / (tocando / batida)


def uniao(a, b, tol=0.07):
    """Todas as notas de a + as de b que a não tem (mesma nota, ataque a até 70 ms)."""
    idx = {}
    for n in a:
        idx.setdefault(n["nota"], []).append(n["inicio"])
    return [dict(n) for n in a] + [dict(n) for n in b
                                   if not any(abs(t - n["inicio"]) < tol for t in idx.get(n["nota"], ()))]


def filtrar(notas, f, outras, batida):
    notas = [dict(n) for n in notas]
    for n in notas:
        n["forca"] = f.de(n["nota"], n["inicio"], n["fim"])
    notas, _ = filtro_oitava(notas)
    notas, _ = filtro_delay(notas, batida)
    notas, _ = filtro_vazamento(notas, outras)
    return notas


def analise_basica(pasta, inst):
    """Notas do Basic Pitch: o <inst>.json se ainda não foi gerado por nós, senão a cópia mais antiga."""
    import glob
    atual = os.path.join(pasta, f"{inst}.json")
    opcoes = sorted(glob.glob(os.path.join(pasta, f"{inst}-analise-*.json")))
    for p in ([atual] if os.path.exists(atual) else []) + opcoes:
        d = ler_json(p)
        if not any("metodo" in f for f in d.get("faixas", [])):
            return {f["nome"]: f["notas"] for f in d["faixas"]}
    return {}


# ---------- principal ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pasta")
    ap.add_argument("--faixas", nargs="*")
    ap.add_argument("--saida")
    a = ap.parse_args()

    acordes = ler_json(os.path.join(a.pasta, "acordes.json"))
    _, wavs = faixas_wav(a.pasta)
    alvo = [k for k in wavs if (a.faixas and k in a.faixas) or (not a.faixas and TECLADO.match(k))]
    if not alvo:
        sys.exit("nenhuma faixa de teclado encontrada")

    destino = a.saida or os.path.join(a.pasta, "teclado.json")
    antigo_p = os.path.join(a.pasta, "teclado.json")
    antigo = ler_json(antigo_p) if os.path.exists(antigo_p) else {"faixas": []}
    antigas = {f["nome"]: f for f in antigo.get("faixas", [])}

    print("medindo força nas faixas:", ", ".join(wavs))
    forca = {k: Forca(p) for k, p in wavs.items()}
    dur = max(f.c.shape[1] for f in forca.values()) * HOP / SR_CQT
    grade, batida = grade_semicolcheias(acordes["batidas"], dur)

    novas = dict(antigas)
    base = analise_basica(a.pasta, "teclado")  # Basic Pitch original (nunca a nossa própria saída)
    outras_de = lambda nome: [f for k, f in forca.items() if k != nome]
    for nome in alvo:
        f = forca[nome]
        cands = {}
        if nome in base:
            cands["basic-pitch"] = [dict(n) for n in base[nome]]
        cands["bytedance"] = piano_bytedance(wavs[nome])
        if "basic-pitch" in cands:
            cands["uniao(bytedance+bp)"] = uniao(cands["bytedance"], cands["basic-pitch"])
        # O leitor de acorde tira as notas dos mesmos picos que a régua mede: compete só em
        # faixa de pad (poucos ataques), senão "ganharia a prova que ele mesmo corrige".
        apb = ataques_por_batida(f, batida)
        if apb <= 0.6 and not PIANO_MODELO.match(nome):
            cands["acorde-segurado"] = acorde_segurado(f, grade, acordes.get("porCompasso", 4))
            if "basic-pitch" in cands:
                cands["uniao(acorde+bp)"] = uniao(cands["acorde-segurado"], cands["basic-pitch"])
        # cada candidata também em versão filtrada
        for k in list(cands):
            cands[k + "+filtros"] = filtrar(cands[k], f, outras_de(nome), batida)
        notas_de = {k: encaixar(v, grade) for k, v in cands.items()}
        nota_de = {k: regua(f, v) for k, v in notas_de.items()}
        escolha = max(nota_de, key=nota_de.get)
        resumo = ", ".join(f"{k} {v:.3f}" for k, v in sorted(nota_de.items(), key=lambda x: -x[1])[:4])
        print(f"  {nome}: escolhida {escolha} ({len(notas_de[escolha])} notas) | melhores: {resumo}")
        notas = notas_de[escolha]
        novas[nome] = {"nome": nome, "melodico": melodico(notas), "metodo": escolha,
                       "regua": round(nota_de[escolha], 3), "notas": notas}

    if os.path.exists(antigo_p) and not a.saida:
        data = antigo.get("gerado") or datetime.date.today().isoformat()
        copia = os.path.join(a.pasta, f"teclado-analise-{data}.json")
        if not os.path.exists(copia):
            shutil.copy2(antigo_p, copia)
            print("análise anterior guardada em", copia)

    saida = {"versao": 2, "gerado": datetime.date.today().isoformat(), "fonte": "ia", "tom": acordes.get("tom"),
             "faixas": [novas[k] for k in sorted(novas)]}
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(saida, f, ensure_ascii=False)
    print("gravado:", destino)


if __name__ == "__main__":
    main()
