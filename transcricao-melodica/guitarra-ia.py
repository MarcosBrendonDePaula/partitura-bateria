"""guitarra-ia.py — limpa as notas de guitarra/violão e calcula a TABLATURA (corda/casa).

Uso:
    python guitarra-ia.py "VS/<pasta>"                       # guitarra.json (faixas EG)
    python guitarra-ia.py "VS/<pasta>" --instrumento violao  # violao.json (faixas AG)
    python guitarra-ia.py <pasta> --saida teste.json --faixas "EG 1"

O que faz, por faixa:
  * Notas: por enquanto as da análise anterior (Basic Pitch) do próprio <instrumento>.json.
  * Filtros (os mesmos do teclado-ia.py): oitava/harmônico da distorção, eco de delay, vazamento.
  * Tablatura: escolhe corda/casa de cada nota com Viterbi — acorde cabe na mão (até 4 casas
    de abertura), e entre um acorde e o próximo a mão anda o mínimo; prefere até a 12ª casa.
  * Encaixa na grade de semicolcheias e guarda a análise anterior (<instrumento>-analise-<data>.json).
"""
import argparse, datetime, importlib.util, itertools, json, os, re, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("teclado_ia", os.path.join(HERE, "teclado-ia.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

# afinação padrão: nome da corda como o site usa ("E" grave ... "e" aguda), MIDI da corda solta
CORDAS = [("E", 40), ("A", 45), ("D", 50), ("G", 55), ("B", 59), ("e", 64)]
CASA_MAX = 19
FAIXAS = {"guitarra": re.compile(r"^(eg|guitar|gtr|guitarra)\b", re.I),
          "violao": re.compile(r"^(ag|acoustic|viol[aã]o)\b", re.I)}


_ft = None


def modelo_guitarra(wav, ckpt):
    """Notas pelo modelo de piano da ByteDance ajustado para guitarra (GuitarSet + efeitos)."""
    global _ft
    import librosa, torch
    from piano_transcription_inference import PianoTranscription, sample_rate
    if _ft is None:
        _ft = PianoTranscription(device="cuda" if torch.cuda.is_available() else "cpu", checkpoint_path=ckpt)
    y, _ = librosa.load(wav, sr=sample_rate, mono=True)
    ev = _ft.transcribe(y, None)["est_note_events"]
    return [{"inicio": float(e["onset_time"]), "fim": float(e["offset_time"]), "nota": int(e["midi_note"])} for e in ev]


def posicoes(nota):
    return [(c, nota - solta) for c, (_, solta) in enumerate(CORDAS) if 0 <= nota - solta <= CASA_MAX]


def digitacoes(acorde, limite=80):
    """Combinações corda/casa de um acorde (notas em ordem crescente): uma nota por corda,
    nota mais grave em corda mais grave, abertura até 4 casas (se não houver, até 6)."""
    opcoes = [posicoes(n) for n in acorde]
    if any(not o for o in opcoes):
        return []
    for abertura in (4, 6):
        saida = []
        for combo in itertools.product(*opcoes):
            cordas = [c for c, _ in combo]
            if any(b <= a for a, b in zip(cordas, cordas[1:])):
                continue
            pres = [k for _, k in combo if k > 0]
            if pres and max(pres) - min(pres) > abertura:
                continue
            saida.append(combo)
            if len(saida) >= limite:
                return saida
        if saida:
            return saida
    return []


def mao(combo):
    pres = [k for _, k in combo if k > 0]
    return sum(pres) / len(pres) if pres else None


def custo_local(combo):
    pres = [k for _, k in combo if k > 0]
    c = 0.0
    if pres:
        c += (max(pres) - min(pres)) * 0.5      # abertura
        c += max(0, max(pres) - 12) * 0.8       # acima da 12ª incomoda
    return c


def tablatura(acordes):
    """acordes: lista de listas de MIDI (em ordem). Devolve, por acorde, a lista (corda, casa) ou None."""
    estados = []  # por acorde: lista de (custo, combo, ultima_mao, ponteiro)
    for ac in acordes:
        cands = digitacoes(ac)
        if not cands:
            estados.append(None)
            continue
        anterior = next((e for e in reversed(estados) if e), None)
        camada = []
        for combo in cands:
            m = mao(combo)
            if anterior is None:
                camada.append((custo_local(combo), combo, m, None))
                continue
            melhor = None
            for k, (c0, _, m0, _) in enumerate(anterior):
                salto = abs(m - m0) if (m is not None and m0 is not None) else 0
                c = c0 + custo_local(combo) + salto
                if melhor is None or c < melhor[0]:
                    melhor = (c, k)
            ultima = m if m is not None else anterior[melhor[1]][2]
            camada.append((melhor[0], combo, ultima, melhor[1]))
        estados.append(camada)
    # volta pelo caminho mais barato
    resultado = [None] * len(acordes)
    k = None
    for i in range(len(estados) - 1, -1, -1):
        camada = estados[i]
        if not camada:
            continue
        if k is None:
            k = min(range(len(camada)), key=lambda j: camada[j][0])
        resultado[i] = camada[k][1]
        k = camada[k][3]
    return resultado


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pasta")
    ap.add_argument("--instrumento", choices=["guitarra", "violao"], default="guitarra")
    ap.add_argument("--faixas", nargs="*")
    ap.add_argument("--saida")
    ap.add_argument("--modelo", default=os.path.join(HERE, "modelos", "guitarra_ft.pth"),
                    help="checkpoint do modelo de guitarra ajustado (ByteDance + GuitarSet)")
    a = ap.parse_args()

    inst = a.instrumento
    acordes = T.ler_json(os.path.join(a.pasta, "acordes.json"))
    _, wavs = T.faixas_wav(a.pasta)
    antigo_p = os.path.join(a.pasta, f"{inst}.json")
    antigo = T.ler_json(antigo_p) if os.path.exists(antigo_p) else {"faixas": []}
    antigas = {f["nome"]: f for f in antigo.get("faixas", [])}
    alvo = [k for k in wavs if (a.faixas and k in a.faixas) or (not a.faixas and FAIXAS[inst].match(k))]
    if not alvo:
        sys.exit(f"nenhuma faixa de {inst} encontrada")

    print("medindo força nas faixas:", ", ".join(wavs))
    forca = {k: T.Forca(p) for k, p in wavs.items()}
    dur = max(f.c.shape[1] for f in forca.values()) * T.HOP / T.SR_CQT
    grade, batida = T.grade_semicolcheias(acordes["batidas"], dur)

    novas = dict(antigas)
    base = T.analise_basica(a.pasta, inst)
    for nome in alvo:
        efeitos = {(round(n["inicio"], 3), n["nota"]): n["ef"]
                   for n in antigas.get(nome, {}).get("notas", []) if n.get("ef")}
        f = forca[nome]
        outras = [g for k, g in forca.items() if k != nome]
        fontes = {}
        if nome in base:
            fontes["basic-pitch"] = [dict(n) for n in base[nome]]
        if os.path.exists(a.modelo):
            fontes["guitarra-ft"] = modelo_guitarra(wavs[nome], a.modelo)
            if "basic-pitch" in fontes:
                fontes["uniao(ft+bp)"] = T.uniao(fontes["guitarra-ft"], fontes["basic-pitch"])
        if not fontes:
            print(f"  {nome}: sem modelo nem análise anterior — pulada")
            continue
        cands = {}
        for fonte, cru in fontes.items():
            for n in cru:
                n["forca"] = f.de(n["nota"], n["inicio"], n["fim"])
            cands[fonte] = cru
            cands[fonte + "+filtros"] = T.filtro_vazamento(
                T.filtro_delay(T.filtro_oitava(cru)[0], batida)[0], outras)[0]
        nota_de = {k: T.regua(f, v) for k, v in cands.items()}
        # O modelo ajustado ganhou do Basic Pitch no GuitarSet (gabarito), mas perdeu nas guitarras
        # de louvor medidas pela régua: aqui a escolha é livre, pela régua.
        escolha = max(nota_de, key=nota_de.get)
        notas = cands[escolha]
        t0 = len(fontes.get("basic-pitch", []))
        resumo = ", ".join(f"{k} {v:.3f}" for k, v in sorted(nota_de.items(), key=lambda x: -x[1])[:3])
        forcas = {(n["inicio"], n["nota"]): n["forca"] for n in notas}
        notas = T.encaixar(notas, grade)

        # agrupa por ataque; acorde com mais de 6 notas perde as mais fracas
        por_ataque = {}
        for n in notas:
            por_ataque.setdefault(n["inicio"], []).append(n)
        tempos = sorted(por_ataque)
        grupos = []
        for t in tempos:
            g = sorted(por_ataque[t], key=lambda n: n["nota"])
            while len(g) > 6:
                g.remove(min(g, key=lambda n: forcas.get((n["inicio"], n["nota"]), 0)))
            grupos.append(g)
        # acorde que nem com abertura 6 cabe na mão: tira a nota mais fraca até caber
        for g in grupos:
            while len(g) > 1 and not digitacoes([n["nota"] for n in g]):
                g.remove(min(g, key=lambda n: forcas.get((n["inicio"], n["nota"]), 0)))
        tab = tablatura([[n["nota"] for n in g] for g in grupos])
        sem = 0
        final = []
        for g, combo in zip(grupos, tab):
            for i, n in enumerate(g):
                if combo:
                    n["corda"], n["casa"] = CORDAS[combo[i][0]][0], combo[i][1]
                else:
                    sem += 1
                ef = efeitos.get((n["inicio"], n["nota"]))
                if ef:
                    n["ef"] = ef
                final.append(n)
        print(f"  {nome}: escolhida = {escolha} | {t0} → {len(final)} notas | {resumo} | "
              f"sem posição na tablatura: {sem}")
        novas[nome] = {"nome": nome, "melodico": T.melodico(final), "metodo": escolha,
                       "regua": round(nota_de[escolha], 3), "notas": final}

    if os.path.exists(antigo_p) and not a.saida:
        data = antigo.get("gerado") or datetime.date.today().isoformat()
        copia = os.path.join(a.pasta, f"{inst}-analise-{data}.json")
        if not os.path.exists(copia):
            shutil.copy2(antigo_p, copia)
            print("análise anterior guardada em", copia)

    saida = {"versao": 2, "gerado": datetime.date.today().isoformat(), "fonte": "ia", "tom": acordes.get("tom"),
             "faixas": [novas[k] for k in sorted(novas)]}
    with open(a.saida or antigo_p, "w", encoding="utf-8") as f:
        json.dump(saida, f, ensure_ascii=False)
    print("gravado:", a.saida or antigo_p)


if __name__ == "__main__":
    main()
