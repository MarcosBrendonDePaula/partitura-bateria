"""Verificador de padrões da bateria.

Bateria é repetitiva: a maioria dos compassos segue alguns "grooves". Este script
  1. divide a transcrição em compassos (4/4, 48 posições = semicolcheia e tercina)
  2. agrupa compassos parecidos e calcula o groove-modelo de cada grupo (voto da maioria)
  3. classifica cada compasso:  igual | variação | QUEBRA (virada, convenção, parada)
  4. limpa erros prováveis: nota FRACA que só aparece num compasso que segue o padrão
     é tratada como vazamento e removida. Quebras de padrão NÃO são mexidas.
  5. gera relatório + MIDI/JSON limpos

Uso: python padroes.py rewrite [keep ...]
"""
import sys
import json
from pathlib import Path
from collections import Counter

import numpy as np

from transcrever import gerar_midi

SLOTS = 48           # por compasso de 4/4 (12 por tempo)
TEMPOS = 4
LIMIAR_GRUPO = 0.70  # similaridade mínima para entrar num grupo
LIMIAR_QUEBRA = 0.45 # abaixo disso de qualquer groove = quebra
FRACA = 0.40         # força abaixo disso pode ser vazamento
PECAS = []  # preenchido pelo kit de cada música


def slot(batida):
    return int(round((batida % TEMPOS) * SLOTS / TEMPOS)) % SLOTS


def compassos(notas):
    por = {}
    for n in notas:
        c = int(n["batida"] // TEMPOS)
        por.setdefault(c, []).append(n)
    return por


def assinatura(lista):
    """Conjunto de (peça, posição). Pratos de condução contam juntos (hh/ride)."""
    return {(n["peca"], slot(n["batida"])) for n in lista}


def similaridade(a, b):
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def agrupar(assins):
    grupos = []  # {modelo:set, membros:[c]}
    for c, s in assins.items():
        if len(s) < 3:
            continue
        melhor, sim = None, 0
        for g in grupos:
            x = similaridade(s, g["modelo"])
            if x > sim:
                melhor, sim = g, x
        if melhor and sim >= LIMIAR_GRUPO:
            melhor["membros"].append(c)
            cont = Counter(e for m in melhor["membros"] for e in assins[m])
            metade = len(melhor["membros"]) / 2
            melhor["modelo"] = {e for e, k in cont.items() if k >= metade}
        else:
            grupos.append({"modelo": set(s), "membros": [c]})
    grupos.sort(key=lambda g: -len(g["membros"]))
    return [g for g in grupos if len(g["membros"]) >= 2]


def desenhar(modelo):
    """Grade ASCII em semicolcheias (16 colunas)."""
    linhas = []
    for p in PECAS:
        pos = {s for (q, s) in modelo if q == p}
        if not pos:
            continue
        cel = []
        for i in range(16):
            s = i * 3
            cel.append("x" if s in pos else ("3" if (s + 1) in pos or (s + 2) in pos else "-"))
        linhas.append(f"    {p:12s} |" + "".join(c + (" " if i % 4 == 3 else "") for i, c in enumerate(cel)) + "|")
    return "\n".join(linhas)


def processar(nome):
    arq = Path("partituras") / f"{nome}_bateria.json"
    dados = json.loads(arq.read_text(encoding="utf-8"))
    notas, grade = dados["notas"], dados["grade"]
    kit = dados.get("kit", {})
    PECAS[:] = sorted(kit, key=lambda k: kit[k]["y"]) or sorted({n["peca"] for n in notas})
    por = compassos(notas)
    assins = {c: assinatura(l) for c, l in sorted(por.items())}
    grupos = agrupar(assins)

    rel = [f"# Padrões — {nome}\n", f"BPM ~ {dados['bpm']}, {len(assins)} compassos com notas\n"]
    rel.append(f"## Grooves encontrados ({len(grupos)})\n")
    letra = {}
    for i, g in enumerate(grupos[:8]):
        L = chr(65 + i)
        for c in g["membros"]:
            letra[c] = L
        rel.append(f"### Groove {L} — {len(g['membros'])} compassos\n```\n{desenhar(g['modelo'])}\n```\n")

    removidas, inferidas, linha_tempo, quebras = 0, 0, [], []
    limpas = []
    for c, lista in sorted(por.items()):
        s = assins[c]
        sims = [(similaridade(s, g["modelo"]), i, g) for i, g in enumerate(grupos[:8])]
        sim, gi, g = max(sims, default=(0, -1, None), key=lambda x: x[0])
        if g is None or sim < LIMIAR_QUEBRA:
            tipo = "QUEBRA"
        elif sim >= 0.9:
            tipo = "igual"
        else:
            tipo = "variação"
        seg = grade[min(c * TEMPOS, len(grade) - 1)]
        if tipo == "QUEBRA":
            quebras.append((c, seg, sim, len(lista)))
            limpas += lista
        else:
            for n in lista:
                fora = (n["peca"], slot(n["batida"])) not in g["modelo"]
                # ghost notes são fracas e fora do groove de propósito: nunca removê-las
                if not n.get("ghost") and (fora and n["forca"] < FRACA and tipo == "igual" or (fora and n["forca"] < FRACA * 0.6)):
                    removidas += 1
                    continue
                limpas.append(n)
            # condução (chimbal/ride) é contínua: se o compasso segue o groove, completa as batidas que faltaram
            if sim >= 0.8:
                tem = {(n["peca"], slot(n["batida"])) for n in lista}
                for peca, sl in g["modelo"]:
                    if peca.startswith(("hh", "ride")) and (peca, sl) not in tem:
                        b = c * TEMPOS + sl * TEMPOS / SLOTS
                        nota = next((n["nota"] for n in notas if n["peca"] == peca), 42)
                        limpas.append({"peca": peca, "nota": nota, "batida": round(b, 4),
                                       "tempo": None, "forca": 0.35, "inferida": True})
                        inferidas += 1
        linha_tempo.append(f"{c+1:4d} {int(seg//60)}:{seg%60:05.2f}  {chr(65+gi) if tipo!='QUEBRA' else '!'}  {tipo:8s} ({sim:.2f})")

    rel.append(f"## Quebras de padrão ({len(quebras)})\nViradas, convenções, paradas ou trechos mal transcritos — vale conferir no ouvido.\n")
    for c, seg, sim, k in quebras:
        rel.append(f"- compasso {c+1} @ {int(seg//60)}:{seg%60:05.2f} — {k} notas, similaridade {sim:.2f}")
    rel.append(f"\n## Limpeza\n{removidas} notas fracas fora do padrão removidas ({len(notas)} → {len(limpas)}).\n")
    rel.append("## Linha do tempo\n```\n" + "\n".join(linha_tempo) + "\n```\n")

    saida = Path("partituras")
    (saida / f"{nome}_padroes.md").write_text("\n".join(rel), encoding="utf-8")
    # ritmos para estudo: cada groove com o compasso que melhor o representa
    def trecho(c):
        a = grade[min(c * TEMPOS, len(grade) - 1)]
        b = grade[min((c + 1) * TEMPOS, len(grade) - 1)]
        return round(float(a), 3), round(float(b), 3)
    ritmos = []
    for i, g in enumerate(grupos[:8]):
        ex = max(g["membros"], key=lambda c: (similaridade(assins[c], g["modelo"]), -c))
        ini, fim = trecho(ex)
        ritmos.append({"letra": chr(65 + i), "compassos": sorted(int(c) for c in g["membros"]),
                       "exemplo": int(ex), "inicio": ini, "fim": fim,
                       "pecas": sorted({p for p, _ in g["modelo"]})})
    viradas = []
    for c, seg, sim, k in quebras:
        if viradas and viradas[-1]["compassos"][-1] == c - 1:
            viradas[-1]["compassos"].append(int(c)); viradas[-1]["fim"] = trecho(c)[1]
        else:
            ini, fim = trecho(c)
            viradas.append({"compassos": [int(c)], "inicio": ini, "fim": fim})
    dados_l = dict(dados, notas=sorted(limpas, key=lambda n: (n["batida"], n["nota"])),
                   compassos={str(c): t.split()[3] for c, t in zip(sorted(por), linha_tempo)},
                   ritmos=ritmos, viradas=viradas)
    (saida / f"{nome}_bateria_limpo.json").write_text(json.dumps(dados_l, ensure_ascii=False), encoding="utf-8")
    gerar_midi(dados_l["notas"], np.array(grade), saida / f"{nome}_bateria_limpo.mid")
    print(f"{nome}: {len(grupos)} grooves, {len(quebras)} quebras, {removidas} removidas, {inferidas} completadas "
          f"-> partituras/{nome}_padroes.md")


if __name__ == "__main__":
    for n in sys.argv[1:] or ["keep", "rewrite"]:
        processar(n)
