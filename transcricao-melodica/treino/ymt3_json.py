"""Roda o YourMT3+ (YPTF.MoE+Multi noPS) num WAV e grava as notas em JSON.

uso: python ymt3_json.py <entrada.wav> <saida.json> [--subir N]
--subir N: sobe o áudio N semitons antes de transcrever e desce as notas N depois.
"""
import sys, os, json, argparse
RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(RAIZ, "amt", "src"))
CWD0 = os.getcwd()
os.chdir(RAIZ)

import torch, torchaudio, librosa, numpy as np
from collections import Counter
from model_helper import load_model_checkpoint
from utils.audio import slice_padded_array
from utils.note2event import mix_notes
from utils.event2note import merge_zipped_note_events_and_ties_to_notes

ARGS = ["mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops@last.ckpt", "-p", "2024",
        "-tk", "mc13_full_plus_256", "-dec", "multi-t5", "-nl", "26", "-enc", "perceiver-tf", "-sqr", "1",
        "-ff", "moe", "-wf", "4", "-nmoe", "8", "-kmoe", "2", "-act", "silu", "-epe", "rope", "-rp", "1",
        "-ac", "spec", "-hop", "300", "-atc", "1", "-pr", "16"]

_modelo = None


def modelo():
    global _modelo
    if _modelo is None:
        _modelo = load_model_checkpoint(args=ARGS, device="cpu").to("cuda")
    return _modelo


def transcrever(wav, subir=0):
    m = modelo()
    sr = m.audio_cfg["sample_rate"]
    y, _ = librosa.load(wav, sr=sr, mono=True)
    if subir:
        y = librosa.effects.pitch_shift(y, sr=sr, n_steps=subir)
    audio = torch.from_numpy(y).unsqueeze(0)
    seg = slice_padded_array(audio, m.audio_cfg["input_frames"], m.audio_cfg["input_frames"])
    seg = torch.from_numpy(seg.astype("float32")).to("cuda").unsqueeze(1)
    with torch.no_grad():
        toks, _ = m.inference_file(bsz=8, audio_segments=seg)
    inicios = [m.audio_cfg["input_frames"] * i / sr for i in range(seg.shape[0])]
    canais = []
    for ch in range(m.task_manager.num_decoding_channels):
        z, _, _ = m.task_manager.detokenize_list_batches([a[:, ch, :] for a in toks], inicios, return_events=True)
        notas, _ = merge_zipped_note_events_and_ties_to_notes(z)
        canais.append(notas)
    return [{"inicio": round(n.onset, 3), "fim": round(n.offset, 3), "nota": n.pitch - subir,
             "programa": n.program} for n in mix_notes(canais) if not n.is_drum]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("wav"); ap.add_argument("saida"); ap.add_argument("--subir", type=int, default=0)
    a = ap.parse_args()
    notas = transcrever(os.path.join(CWD0, a.wav), a.subir)
    json.dump(notas, open(os.path.join(CWD0, a.saida), "w"))
    print(len(notas), "notas; programas:", Counter(n["programa"] for n in notas).most_common(6))
