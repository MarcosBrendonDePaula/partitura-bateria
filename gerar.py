"""Comando único: do áudio até a partitura.

  python gerar.py musica.mp3                 # música completa (separa a bateria)
  python gerar.py bateria.wav --so-bateria   # áudio que já é só bateria
  python gerar.py musica.mp3 --nome minha    # nome curto para os arquivos de saída

Gera em partituras/: <nome>_bateria(.mid/.json), <nome>_bateria_limpo(.mid/.json),
<nome>_padroes.md — e atualiza a lista usada por partitura.html.
"""
import argparse
import re
import shutil
import sys
import unicodedata
from pathlib import Path

RAIZ = Path(__file__).parent


def nome_curto(arquivo):
    s = unicodedata.normalize("NFKD", Path(arquivo).stem).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-zA-Z0-9]+", "_", s).strip("_").lower() or "musica"


def main():
    ap = argparse.ArgumentParser(description="Gera partitura e MIDI de bateria a partir de um áudio.")
    ap.add_argument("audio", help="arquivo de áudio (mp3, wav, flac...)")
    ap.add_argument("--so-bateria", action="store_true", help="o áudio já é só bateria (pula a separação)")
    ap.add_argument("--nome", help="nome curto para os arquivos de saída (padrão: derivado do arquivo)")
    ap.add_argument("--tons", type=int, help="quantos tons a bateria tem, se você souber (senão o sistema detecta)")
    a = ap.parse_args()
    import os
    src_abs = Path(a.audio).resolve()
    os.chdir(RAIZ)                       # os scripts usam caminhos relativos à raiz do projeto
    a.audio = str(src_abs)

    src = Path(a.audio)
    if not src.exists():
        sys.exit(f"arquivo não encontrado: {src}")
    nome = a.nome or nome_curto(src)

    import transcrever, padroes, gerar_lista  # noqa: F401  (gerar_lista roda ao importar)
    import kit
    kit.TONS_FORCADOS = a.tons

    if a.so_bateria:
        import bateria_direta
        print(f"[1/3] dividindo a bateria em peças ({nome})")
        bateria_direta.processar(str(src), nome)
        print("[2/3] transcrevendo")
        transcrever.processar(nome, "direto")
        rotulo = f"{nome}_direto"
    else:
        import separar
        destino = RAIZ / "musicas" / f"{nome}{src.suffix.lower()}"
        destino.parent.mkdir(exist_ok=True)
        if src.resolve() != destino.resolve():
            shutil.copy(src, destino)
        print(f"[1/3] separando instrumentos ({nome}) — demora alguns minutos na 1ª vez (baixa modelos)")
        separar.processar(destino)
        print("[2/3] transcrevendo")
        transcrever.processar(nome, "melhor")
        rotulo = nome

    print("[3/3] verificando padrões")
    padroes.processar(rotulo)
    import estudo_audio
    print("      gerando clipes de estudo dos ritmos")
    estudo_audio.processar(rotulo)
    import importlib
    importlib.reload(sys.modules["gerar_lista"])
    print(f"\nPronto. Abra partitura.html e escolha '{rotulo}'.")
    print(f"MIDI: partituras/{rotulo}_bateria_limpo.mid")


if __name__ == "__main__":
    main()
