"""Compara modelos de notas com GABARITO (GuitarSet, guitarrista 05), limpo e com efeitos de louvor.

uso: python comparar.py [--n 20] [--ft guitarra_ft.pth]
"""
import argparse, os, random, sys, tempfile
import numpy as np, librosa, soundfile as sf, mir_eval, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import treinar_guitarra as TG


def f1(ref, est):
    if not est:
        return 0.0
    r = np.array([[a, b] for a, b, _ in ref]); rp = librosa.midi_to_hz([p for _, _, p in ref])
    e = np.array([[a, max(b, a + 0.01)] for a, b, _ in est]); ep = librosa.midi_to_hz([p for _, _, p in est])
    return mir_eval.transcription.precision_recall_f1_overlap(r, rp, e, ep, offset_ratio=None)[2]


def basic_pitch(y):
    from basic_pitch.inference import predict, Model
    from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
    global _bp
    if "_bp" not in globals():
        _bp = Model(build_icassp_2022_model_path(FilenameSuffix.onnx))
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as t:
        sf.write(t.name, y, TG.SR)
    _, _, ev = predict(t.name, _bp, onset_threshold=0.5, frame_threshold=0.3, minimum_note_length=58,
                       melodia_trick=True)
    os.remove(t.name)
    return [(a, b, int(p)) for a, b, p, *_ in ev]


def bytedance(y, ckpt=None):
    from piano_transcription_inference import PianoTranscription
    key = ckpt or "piano"
    global _bd
    if "_bd" not in globals():
        _bd = {}
    if key not in _bd:
        _bd[key] = PianoTranscription(device="cuda", checkpoint_path=ckpt) if ckpt else PianoTranscription(device="cuda")
    r = _bd[key].transcribe(y, None)
    return [(e["onset_time"], e["offset_time"], int(e["midi_note"])) for e in r["est_note_events"]]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=20); ap.add_argument("--ft")
    a = ap.parse_args()
    val = [f for f in TG.carregar() if f["nome"].startswith("05_")]
    random.seed(1); val = random.sample(val, min(a.n, len(val)))
    metodos = {"basic-pitch": basic_pitch, "bytedance-piano": bytedance}
    if a.ft:
        metodos["bytedance-guitarra(ft)"] = lambda y: bytedance(y, a.ft)
    res = {(m, c): [] for m in metodos for c in ("limpo", "efeitos")}
    for i, f in enumerate(val):
        random.seed(100 + i); np.random.seed(100 + i)
        versoes = {"limpo": f["y"], "efeitos": TG.efeitos(f["y"].copy())}
        for c, y in versoes.items():
            for m, fn in metodos.items():
                res[(m, c)].append(f1(f["notas"], fn(y)))
        print(f"{i + 1}/{len(val)}", flush=True)
    print(f"\n{'modelo':26}{'limpo':>8}{'efeitos':>9}   (F1 de notas, ataque ±50 ms)")
    for m in metodos:
        print(f"{m:26}{np.mean(res[(m, 'limpo')]):8.3f}{np.mean(res[(m, 'efeitos')]):9.3f}")


if __name__ == "__main__":
    main()
