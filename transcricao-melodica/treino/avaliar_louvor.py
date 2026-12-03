"""Avalia checkpoints de guitarra nas guitarras das MTs de louvor (régua precisão/cobertura) x Basic Pitch.

uso: python avaliar_louvor.py <pasta com as MTs> ck1.pth ck2.pth ...
"""
import glob, importlib.util, os, sys
import librosa, numpy as np
PACOTE = sys.argv.pop(1)
AQUI = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location("T", os.path.join(AQUI, "..", "teclado-ia.py"))
T = importlib.util.module_from_spec(sp); sp.loader.exec_module(T)
from piano_transcription_inference import PianoTranscription, sample_rate

faixas = []
for d in sorted(glob.glob(f"{PACOTE}/*/acordes.json")):
    p = os.path.dirname(d)
    for inst in ("guitarra", "violao"):
        for nome, bp in T.analise_basica(p, inst).items():
            faixas.append((os.path.basename(p).split("-")[0][:14] + " " + nome, f"{p}/faixas/{nome}.wav", bp))

cache = {}
def dados(w):
    if w not in cache:
        y, _ = librosa.load(w, sr=sample_rate, mono=True)
        cache[w] = (y / (np.abs(y).max() + 1e-9) * 0.9, T.Forca(w))
    return cache[w]

col = {"basic-pitch": []}
for ck in sys.argv[1:]:
    col[os.path.basename(ck)] = []
for nome, w, bp in faixas:
    y, f = dados(w)
    col["basic-pitch"].append(T.regua(f, bp))
for ck in sys.argv[1:]:
    m = PianoTranscription(device="cuda", checkpoint_path=ck)
    for nome, w, bp in faixas:
        y, f = dados(w)
        ev = m.transcribe(y, None)["est_note_events"]
        nv = [{"inicio": e["onset_time"], "fim": e["offset_time"], "nota": int(e["midi_note"])} for e in ev]
        col[os.path.basename(ck)].append(T.regua(f, nv))
    print("feito", ck, flush=True)

print(f"\n{'faixa':24}" + "".join(f"{k[:16]:>17}" for k in col))
for i, (nome, _, _) in enumerate(faixas):
    print(f"{nome:24}" + "".join(f"{col[k][i]:17.3f}" for k in col))
print(f"{'MÉDIA':24}" + "".join(f"{np.mean(col[k]):17.3f}" for k in col))
