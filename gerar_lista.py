"""Gera faixas.js com todas as músicas/trilhas separadas, para o player.html."""
import json
from pathlib import Path

raiz = Path(__file__).parent
musicas = {}
for metodo in sorted((raiz / "separado").iterdir()):
    if not metodo.is_dir() or metodo.name.startswith("_"):
        continue
    for musica in sorted(p for p in metodo.iterdir() if p.is_dir()):
        faixas = [str(w.relative_to(raiz)).replace("\\", "/")
                  for w in sorted(musica.rglob("*.wav"))]
        if faixas:
            musicas[f"{musica.name} — {metodo.name}"] = faixas

(raiz / "faixas.js").write_text(
    "window.FAIXAS = " + json.dumps(musicas, ensure_ascii=False, indent=1) + ";\n",
    encoding="utf-8")
print(f"{len(musicas)} conjuntos em faixas.js")

# partituras disponíveis para partitura.html
parts = sorted({p.name.split("_bateria")[0] for p in (raiz / "partituras").glob("*_bateria*.json")})
with open(raiz / "faixas.js", "a", encoding="utf-8") as f:
    f.write("window.PARTITURAS = " + json.dumps(parts) + ";\n")
print(f"{len(parts)} partituras")

# versões .js das partituras (carregáveis por <script>, funcionam em file://)
for j in (raiz / "partituras").glob("*_bateria*.json"):
    j.with_suffix(".js").write_text(
        f"(window.PART ||= {{}})[{json.dumps(j.stem)}] = " + j.read_text(encoding="utf-8") + ";\n",
        encoding="utf-8")
