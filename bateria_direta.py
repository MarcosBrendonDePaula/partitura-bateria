"""Processa um áudio que JÁ é só bateria (sem separar da música).

Copia para separado/direto/<nome>/drums.wav e roda o DrumSep para dividir em peças.
Depois: python transcrever.py --direto <nome>

Uso: python bateria_direta.py "MUSICASVS_DIRETO/arquivo.wav" nome_curto
"""
import sys
import shutil
from pathlib import Path

import separar


def processar(src, nome):
    base = Path("separado/direto") / nome
    base.mkdir(parents=True, exist_ok=True)
    separar.salvar(base / "drums.wav", separar.carregar(src))
    tmp = Path("separado/_tmp") / nome
    pecas = separar.rodar("MDX23C-DrumSep-aufr33-jarredou.ckpt", base / "drums.wav", tmp)
    for stem, y in pecas.items():
        separar.salvar(base / "bateria" / f"{stem}.wav", y)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    processar(sys.argv[1], sys.argv[2])
