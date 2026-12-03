# Transcrição de teclado, guitarra e violão (multitracks de louvor)

Ponte para o site do ministério, no mesmo espírito do `partitura-bateria`. Ela lê a pasta de um VS
(`acordes.json` + `faixas/*.wav`) e grava `teclado.json`, `guitarra.json` e `violao.json` no formato
do site (`versao: 2`). Antes de gravar, guarda a análise anterior como `<instrumento>-analise-<data>.json`.

## Uso

```
python teclado-ia.py  "VS/<Título-Título-Tom-BPMbpm>"
python guitarra-ia.py "VS/<pasta>"                         # faixas EG  -> guitarra.json
python guitarra-ia.py "VS/<pasta>" --instrumento violao    # faixas AG  -> violao.json
# --saida teste.json para não sobrescrever; --faixas "EG 1" "EG 2" para escolher faixas
```

Ambiente: Python 3.12, `torch` com CUDA, `piano_transcription_inference`, `librosa`, `soundfile`, `mido`
e `basic-pitch` (instale com `pip install --no-deps basic-pitch`, depois `onnxruntime pretty_midi resampy`).
O pacote da ByteDance baixa o checkpoint com `wget`, que não existe no Windows. Nesse caso, baixe à mão de
https://zenodo.org/record/4034264 para `~/piano_transcription_inference_data/`.

## Como funciona

- **Candidatas por faixa:**
  - Basic Pitch: a análise original, lida de `<instrumento>.json` ou da cópia mais antiga.
  - Modelo de piano da ByteDance (Kong et al.).
  - União dos dois.
  - Leitor de **acorde segurado**, só em faixas de pad: as notas sustentadas são lidas do espectro a cada meio compasso.
  - Guitarra: o modelo **ajustado para guitarra**, se existir em `modelos/guitarra_ft.pth`.
  - Cada candidata também passa por filtros de oitava/harmônico, eco de delay e vazamento entre faixas.
- **Escolha automática pela régua:** fica a candidata com maior F1 quadro a quadro entre as notas e os picos
  do espectro da própria faixa (precisão: a nota soa; cobertura: cada pico é nota ou harmônico de uma nota).
  A régua foi validada: cai com nota inventada, nota faltando, erro de oitava e eco.
  O método escolhido e a nota ficam em `metodo` e `regua` em cada faixa.
- **Tablatura** (`guitarra-ia.py`): Viterbi sobre as digitações possíveis. Nota mais grave em corda
  mais grave, acorde com abertura de até 4 casas (6 se não couber), mínimo deslocamento da mão e
  preferência até a 12ª casa. Cada nota recebe `corda` (`E A D G B e`) e `casa`.
- Tudo é encaixado na grade de semicolcheias das `batidas` do `acordes.json`.

## Resultados (4 MTs: Vitorioso És, Clamo Jesus, Tributo à Yehovah, Tudo Entregarei)

- **Piano e Keys:** pela régua, o Basic Pitch continua melhor que o ByteDance em todas as faixas.
- **Pads e Organ:** o acorde segurado mais o Basic Pitch venceu em 7 faixas. Pode haver viés, porque o leitor usa os
  mesmos picos que a régua.
- **Filtros:** efeito quase nulo (menos de 0,005 na régua).
- **YourMT3+:** pior nos pads (erra a oitava do grave e perde troca de acorde). Descartado (`treino/ymt3_json.py`).
- **Guitarra, com gabarito** (GuitarSet, guitarrista 05, F1 de notas, ataque ±50 ms):

| modelo | limpo | com efeitos |
|---|---|---|
| Basic Pitch | 0,777 | 0,621 |
| ByteDance de piano | 0,795 | 0,560 |
| ByteDance ajustado (GuitarSet + efeitos sintéticos) | **0,928** | **0,796** |

  Nas guitarras de louvor, porém, o modelo ajustado perde para o Basic Pitch na régua (cerca de 0,55–0,60
  contra 0,73). Pesam o volume baixo das faixas e o timbre (swells, reverb longo, delay com feedback), que
  o GuitarSet não tem. Por isso a escolha fica livre pela régua, e na prática fica o Basic Pitch.

## Próximo passo: treinar com as correções do grupo

Os ganhos sem dados próprios se esgotaram. `treino/treinar_guitarra.py` já faz o ajuste fino. Basta trocar
o GuitarSet pelos compassos de `<instrumento>-correcoes.json` mais o áudio da faixa. Com cerca de 30
compassos corrigidos por instrumento já dá para medir com gabarito; com algumas centenas, dá para treinar.

## Treino (`treino/`)

- `treinar_guitarra.py`: ajusta o modelo da ByteDance com GuitarSet
  (https://zenodo.org/records/3371780: `annotation.zip` e `audio_mono-pickup_mix.zip`, extraídos em
  `annotation/` e `audio/` ao lado do script). Aplica efeitos aleatórios (distorção, EQ, delay, reverb,
  swell, volume) e salva um checkpoint a cada 500 passos.
- `comparar.py`: F1 com gabarito no GuitarSet, limpo e com efeitos, entre Basic Pitch, ByteDance e o modelo ajustado.
- `avaliar_louvor.py <pasta das MTs> ck1.pth ...`: régua dos checkpoints nas guitarras das MTs contra o Basic Pitch.
- `ymt3_json.py`: executor do YourMT3+ (fica dentro do clone de https://huggingface.co/spaces/mimbres/YourMT3).

Os checkpoints (cerca de 170 MB) e o áudio não vão para o git.
