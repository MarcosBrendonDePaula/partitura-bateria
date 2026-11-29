"""Pipeline de separação "melhor de todos".

1. Voz: ensemble (média) de BS-RoFormer 1297 + MelBand RoFormer Kim  -> vocals
   Instrumental = mix - vocals (sem perda, nada some)
2. Instrumental -> htdemucs_ft (drums, bass, other)
   Instrumental -> htdemucs_6s (guitar, piano)
   Drums = média entre htdemucs_ft e kuielab_b_drums (MDX)
3. Drums -> MDX23C DrumSep (kick, snare, toms, hh, ride, crash)

Uso: python separar.py musicas/keep.mp3 [outros.mp3 ...]
"""
import re
import sys
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa
from audio_separator.separator import Separator

SR = 44100
MODELOS = Path(__file__).parent / "modelos"


def carregar(path):
    y, _ = librosa.load(str(path), sr=SR, mono=False)
    if y.ndim == 1:
        y = np.stack([y, y])
    return y.T  # (n, 2)


def igualar(*arrs):
    n = min(len(a) for a in arrs)
    return [a[:n] for a in arrs]


def rodar(modelo, entrada, tmp):
    """Roda um modelo e devolve {stem_minusculo: array}."""
    tmp.mkdir(parents=True, exist_ok=True)
    sep = Separator(output_dir=str(tmp), model_file_dir=str(MODELOS),
                    output_format="WAV", log_level=30)
    sep.load_model(model_filename=modelo)
    arquivos = sep.separate(str(entrada))
    out = {}
    for f in arquivos:
        f = Path(f) if Path(f).is_absolute() else tmp / f
        stem = re.search(r"_\(([^)]+)\)", f.name).group(1).lower()
        out[stem] = carregar(f)
    return out


def salvar(path, y):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, SR, subtype="PCM_24")
    print("  ->", path)


def processar(mp3):
    mp3 = Path(mp3)
    nome = mp3.stem
    base = Path("separado/melhor") / nome
    tmp = Path("separado/_tmp") / nome
    mix = carregar(mp3)
    print(f"\n=== {nome} ===")

    # 1) voz por ensemble
    print("[1/3] voz (ensemble RoFormer)")
    a = rodar("model_bs_roformer_ep_317_sdr_12.9755.ckpt", mp3, tmp / "bs")["vocals"]
    b = rodar("vocals_mel_band_roformer.ckpt", mp3, tmp / "mel")["vocals"]
    mix, a, b = igualar(mix, a, b)
    vocals = (a + b) / 2
    inst = mix - vocals
    salvar(base / "vocals.wav", vocals)
    salvar(base / "instrumental.wav", inst)

    # 2) instrumentos a partir do instrumental
    print("[2/3] instrumentos")
    ft = rodar("htdemucs_ft.yaml", base / "instrumental.wav", tmp / "ft")
    s6 = rodar("htdemucs_6s.yaml", base / "instrumental.wav", tmp / "6s")
    kb = rodar("kuielab_b_drums.onnx", base / "instrumental.wav", tmp / "kb")
    d1, d2, bass, other, guitar, piano = igualar(
        ft["drums"], kb["drums"], ft["bass"], ft["other"], s6["guitar"], s6["piano"])
    drums = (d1 + d2) / 2
    salvar(base / "drums.wav", drums)
    salvar(base / "bass.wav", bass)
    salvar(base / "guitar.wav", guitar)
    salvar(base / "piano.wav", piano)
    salvar(base / "other.wav", other)

    # 3) peças da bateria
    print("[3/3] peças da bateria (DrumSep)")
    pecas = rodar("MDX23C-DrumSep-aufr33-jarredou.ckpt", base / "drums.wav", tmp / "ds")
    for stem, y in pecas.items():
        salvar(base / "bateria" / f"{stem}.wav", y)

    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    for arq in sys.argv[1:]:
        processar(arq)
