"""Ajusta (fine-tune) o modelo de piano da ByteDance para guitarra, com GuitarSet + efeitos sintéticos.

Receita no espírito de Riley et al. (ICASSP 2024), com aumento de dados de efeitos
(distorção, delay, reverb, EQ) para chegar perto da guitarra de louvor.

uso: python treinar_guitarra.py [--passos 4000] [--lote 6]
saída: guitarra_ft.pth (mesmo formato do checkpoint de piano: {"model": state_dict})
"""
import argparse, glob, json, os, random, time
import numpy as np, torch, librosa, scipy.signal as sg
from piano_transcription_inference.models import Note_pedal

RAIZ = os.path.dirname(os.path.abspath(__file__))
SR, FPS, NB, NOTA0 = 16000, 100, 88, 21
SEG = 10.0
J = 5  # quadros da regressão de ataque/fim (como Kong et al.)
CKPT_PIANO = os.path.expanduser("~/piano_transcription_inference_data/note_F1=0.9677_pedal_F1=0.9186.pth")


def ler_notas(jams):
    d = json.load(open(jams))
    notas = []
    for an in d["annotations"]:
        if an["namespace"] != "note_midi":
            continue
        for o in an["data"]:
            notas.append((o["time"], o["time"] + o["duration"], int(round(o["value"]))))
    return notas


def carregar():
    import pickle
    cache = os.path.join(RAIZ, "cache_16k.pkl")
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    faixas = _carregar()
    pickle.dump(faixas, open(cache, "wb"), protocol=4)
    return faixas


def _carregar():
    faixas = []
    for jf in sorted(glob.glob(os.path.join(RAIZ, "annotation", "**", "*.jams"), recursive=True)):
        base = os.path.basename(jf)[:-5]
        wav = glob.glob(os.path.join(RAIZ, "audio", "**", base + "*.wav"), recursive=True)
        if not wav:
            continue
        y, _ = librosa.load(wav[0], sr=SR, mono=True)
        faixas.append({"nome": base, "y": y.astype(np.float32), "notas": ler_notas(jf)})
    return faixas


def alvos(notas, t0, n_q, seg=SEG):
    fr = np.zeros((n_q, NB), np.float32)
    on = np.zeros((n_q, NB), np.float32)
    off = np.zeros((n_q, NB), np.float32)
    for a, b, p in notas:
        k = p - NOTA0
        if not 0 <= k < NB or b < t0 or a > t0 + seg:
            continue
        ia, ib = (a - t0) * FPS, (b - t0) * FPS
        fr[max(0, int(ia)):min(n_q, int(ib) + 1), k] = 1
        for c, arr in ((ia, on), (ib, off)):
            for q in range(int(c) - J, int(c) + J + 1):
                if 0 <= q < n_q:
                    arr[q, k] = max(arr[q, k], 1 - abs(q - c) / J)
    return fr, on, off


# ---------- efeitos para aproximar guitarra de louvor ----------
def efeitos(y):
    y = y / (np.abs(y).max() + 1e-6)
    if random.random() < 0.4:  # distorção / overdrive
        g = random.uniform(2, 25)
        y = np.tanh(g * y) / np.tanh(g)
    if random.random() < 0.5:  # EQ: passa-altas/baixas aleatório
        lo, hi = random.uniform(60, 200), random.uniform(3000, 7500)
        b, a = sg.butter(2, [lo / (SR / 2), hi / (SR / 2)], "band")
        y = sg.lfilter(b, a, y)
    if random.random() < 0.3:  # swell (pedal de volume / ataque lento)
        env = np.ones(len(y))
        for t in np.flatnonzero(np.abs(np.diff(np.sign(np.diff(np.abs(y[::400]))))) > 0)[::7] * 400:
            n = int(SR * random.uniform(0.1, 0.5))
            env[t:t + n] *= np.linspace(0, 1, len(env[t:t + n]))
        y = y * env
    if random.random() < 0.6:  # delay (louvor: muito comum, feedback alto)
        d = int(SR * random.uniform(0.2, 0.6)); fb = random.uniform(0.2, 0.7)
        z = y.copy()
        for k in range(1, 4):
            if d * k < len(y):
                z[d * k:] += (fb ** k) * y[:-d * k]
        y = z
    if random.random() < 0.5:  # reverb (ruído com decaimento)
        t = random.uniform(0.5, 6.0)
        ir = np.random.randn(int(SR * t)) * np.exp(-np.arange(int(SR * t)) / (SR * t / 6))
        y = y + random.uniform(0.1, 0.8) * sg.fftconvolve(y, ir)[: len(y)] / (np.abs(ir).sum() ** 0.5 + 1e-6)
    if random.random() < 0.3:  # ruído de fundo / vazamento leve
        y = y + random.uniform(0.002, 0.02) * np.random.randn(len(y))
    return (y / (np.abs(y).max() + 1e-6) * 10 ** random.uniform(-1.7, -0.05)).astype(np.float32)  # pico 0,02..0,9


SEG_TREINO = 5.0  # trecho menor no treino = cabe na memória da GPU


def lote(faixas, n, aumentar=True):
    xs, F, O, OF = [], [], [], []
    n_am, n_q = int(SEG_TREINO * SR), int(SEG_TREINO * FPS) + 1
    for _ in range(n):
        f = random.choice(faixas)
        t0 = random.uniform(0, max(0.0, len(f["y"]) / SR - SEG_TREINO))
        y = f["y"][int(t0 * SR): int(t0 * SR) + n_am]
        y = np.pad(y, (0, n_am - len(y)))
        if aumentar:
            y = efeitos(y)
        fr, on, off = alvos(f["notas"], t0, n_q, SEG_TREINO)
        xs.append(y); F.append(fr); O.append(on); OF.append(off)
    t = lambda a: torch.from_numpy(np.stack(a)).cuda()
    return t(xs), t(F), t(O), t(OF)


def bce(p, y):
    return torch.nn.functional.binary_cross_entropy(p.clamp(1e-7, 1 - 1e-7), y)


def avaliar(modelo, faixas):
    """F1 de notas (só ataque, 50 ms) no conjunto de validação, com o pós-processador do pacote."""
    import mir_eval
    from piano_transcription_inference.utilities import RegressionPostProcessor
    pp = RegressionPostProcessor(FPS, NB, onset_threshold=0.3, offset_threshold=0.3,
                                 frame_threshold=0.1, pedal_offset_threshold=0.2)
    modelo.eval(); f1s = []
    with torch.no_grad():
        for f in faixas:
            n = int(SEG * SR); y = f["y"]
            y = np.pad(y, (0, (-len(y)) % n)).reshape(-1, n)
            outs = {}
            for i in range(0, len(y), 4):
                o = modelo.note_model(torch.from_numpy(y[i:i + 4]).cuda())
                for k, v in o.items():
                    for seg in v.cpu().numpy():  # (quadros, 88) por trecho de 10 s
                        outs.setdefault(k, []).append(seg[: int(SEG * FPS)])
            od = {k: np.concatenate(v, axis=0) for k, v in outs.items()}
            od["velocity_output"] = np.full_like(od["frame_output"], 0.6)
            ev, _ = pp.output_dict_to_midi_events(od)
            est = np.array([[e["onset_time"], e["offset_time"]] for e in ev]).reshape(-1, 2)
            ep = np.array([librosa.midi_to_hz(e["midi_note"]) for e in ev])
            ref = np.array([[a, b] for a, b, _ in f["notas"]]).reshape(-1, 2)
            rp = np.array([librosa.midi_to_hz(p) for _, _, p in f["notas"]])
            if len(est) == 0:
                f1s.append(0.0); continue
            _, _, f1, _ = mir_eval.transcription.precision_recall_f1_overlap(ref, rp, est, ep, offset_ratio=None)
            f1s.append(f1)
    modelo.train()
    return float(np.mean(f1s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passos", type=int, default=4000)
    ap.add_argument("--lote", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--sem-aval-inicial", action="store_true")
    ap.add_argument("--inicio", help="checkpoint para continuar (padrão: o de piano)")
    ap.add_argument("--nome", default="guitarra_ft.pth")
    a = ap.parse_args()
    random.seed(0); np.random.seed(0); torch.manual_seed(0)

    todas = carregar()
    val = [f for f in todas if f["nome"].startswith("05_")]
    random.seed(1); val = random.sample(val, 12)
    tre = [f for f in todas if not f["nome"].startswith("05_")]
    print(f"faixas: treino {len(tre)}, validação {len(val)}", flush=True)

    modelo = Note_pedal(frames_per_second=FPS, classes_num=NB)
    modelo.load_state_dict(torch.load(a.inicio or CKPT_PIANO, map_location="cpu", weights_only=False)["model"], strict=False)
    modelo.note_model.cuda()  # o pedal (piano) fica fora da GPU
    for p in modelo.note_model.velocity_model.parameters():  # sem intensidade no GuitarSet
        p.requires_grad = False
    for p in modelo.note_model.velocity_fc.parameters() if hasattr(modelo.note_model, "velocity_fc") else []:
        p.requires_grad = False
    f1_0 = avaliar(modelo, val) if not a.sem_aval_inicial else 0.794
    print(f"F1 do modelo de PIANO na guitarra (antes): {f1_0:.3f}", flush=True)

    opt = torch.optim.Adam([p for p in modelo.note_model.parameters() if p.requires_grad], lr=a.lr)
    escala = torch.amp.GradScaler("cuda")
    melhor, t = f1_0, time.time()
    for passo in range(1, a.passos + 1):
        x, F, O, OF = lote(tre, a.lote)
        o = modelo.note_model(x)  # fp32: em fp16 o espectrograma estoura (NaN)
        o = {k: torch.nan_to_num(v, nan=0.5) for k, v in o.items()}
        n = min(o["frame_output"].shape[1], F.shape[1])
        perda = bce(o["frame_output"][:, :n], F[:, :n]) + bce(o["reg_onset_output"][:, :n], O[:, :n]) \
            + bce(o["reg_offset_output"][:, :n], OF[:, :n])
        opt.zero_grad(); perda.backward()
        torch.nn.utils.clip_grad_norm_(modelo.note_model.parameters(), 3.0)
        opt.step()
        if passo % 100 == 0 or passo in (1, 10, 30):
            print(f"passo {passo} perda {perda.item():.4f} ({time.time() - t:.0f}s)", flush=True)
        if passo % 500 == 0:
            f1 = avaliar(modelo, val)
            print(f"  validação F1 = {f1:.3f}", flush=True)
            torch.save({"model": {"note_model": modelo.note_model.state_dict(),
                                  "pedal_model": modelo.pedal_model.state_dict()}},
                       os.path.join(RAIZ, a.nome.replace(".pth", f"_p{passo}.pth")))
            if f1 > melhor:
                melhor = f1
                torch.save({"model": {"note_model": modelo.note_model.state_dict(), "pedal_model": modelo.pedal_model.state_dict()}}, os.path.join(RAIZ, a.nome))
                print("  salvo guitarra_ft.pth", flush=True)
    print(f"fim: F1 piano {f1_0:.3f} -> melhor ajustado {melhor:.3f}")


if __name__ == "__main__":
    main()
