# Partitura de Bateria

Gera **partitura e MIDI de bateria a partir de um MP3** — separa a bateria da música, divide em peças,
transcreve cada batida, descobre o kit e escreve a partitura como nas apostilas de bateria
(duas vozes, notas ligadas por tempo), com player que acompanha a música em tempo real.

## Pipeline

```
MP3 ─► separar.py ─► transcrever.py ─► padroes.py ─► partitura.html
        │              │                 │
        │              │                 └ grooves, quebras de padrão, limpeza
        │              └ grade de tempo, quantização, kit, MIDI/JSON
        └ voz, baixo, guitarra, piano, bateria ─► bumbo, caixa, tons, chimbal, ride, crash
```

| Etapa | O que faz |
|---|---|
| **Separação** (`separar.py`) | Ensemble de modelos: BS-RoFormer + MelBand RoFormer (voz), htdemucs_ft / htdemucs_6s (instrumentos), média com MDX para bateria, e **DrumSep** para dividir a bateria em peças. |
| **Bateria pronta** (`bateria_direta.py`) | Para áudios que já são só bateria: pula a separação e roda o DrumSep direto. |
| **Transcrição** (`transcrever.py`) | Detecta ataques por peça; acha BPM e grade (testa metade/dobro e o tempo 1 pelo backbeat); corrige pulos do beat tracker; **refina a grade** para seguir o baterista; quantiza **tempo a tempo** escolhendo semicolcheia, tercina, sextina ou fusa. |
| **Kit** (`kit.py`) | Descobre o kit de cada música: nº de tons pela altura (Hz), chimbal aberto/fechado, ride/cúpula, crashes — Gaussian Mixture + BIC. |
| **Padrões** (`padroes.py`) | Agrupa compassos em grooves, aponta **quebras de padrão** (viradas), remove notas fracas fora do padrão e completa a condução. |
| **Medição** (`medir.py`) | Erro (ms) entre o ataque real e a posição na partitura. |
| **Partitura** (`partitura.html`) | Notação em duas vozes (mãos ↑ / pés ↓), barras por tempo, pausas, quiálteras, sinal de repetição (%), marcações ♩ = BPM, cursor sincronizado com o áudio. |
| **Player** (`player.html`) | Mixer das trilhas separadas com mute/solo/volume. |

## Instalação (Windows, GPU NVIDIA)

```bash
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install -r requirements.txt
```
Os modelos (~2 GB) são baixados para `modelos/` na primeira execução.

## Uso

```bash
# música completa
.venv\Scripts\python separar.py musicas/minha_musica.mp3
.venv\Scripts\python transcrever.py minha_musica
.venv\Scripts\python padroes.py minha_musica

# áudio que já é só bateria
.venv\Scripts\python bateria_direta.py "bateria.wav" nome
.venv\Scripts\python transcrever.py --direto nome
.venv\Scripts\python padroes.py nome_direto

# atualiza a lista e abre
.venv\Scripts\python gerar_lista.py
```
Abra `partitura.html` no navegador (funciona direto do disco). O `player.html` precisa de servidor local:
`abrir_player.bat`.

Saídas em `partituras/`: `<nome>_bateria.mid` / `.json` (bruta), `_limpo` (após o verificador de padrões)
e `<nome>_padroes.md` (relatório de grooves e quebras).

## Limitações

- Compasso assumido 4/4.
- Chimbal aberto e cúpula do ride ainda são detectados de forma conservadora.
- Flams podem virar duas fusas.
- O beat tracker pode pular um tempo em músicas com muita variação; o sistema corrige parte disso.

## Aviso

Não inclua áudio, partituras ou apostilas protegidos por direitos autorais no repositório — o `.gitignore` já
exclui `musicas/`, `separado/`, `apostilas/` e `partituras/`. Use o sistema apenas com material que você tem
direito de usar.
