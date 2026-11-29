# Partitura de Bateria

Transforma uma música (MP3/WAV) em **partitura e MIDI de bateria**, automaticamente.

```bash
python gerar.py minha_musica.mp3
```

Depois abra **`partitura.html`** no navegador: a música toca e a partitura acompanha em tempo real.

![pipeline](https://img.shields.io/badge/MP3-%E2%86%92%20separa%C3%A7%C3%A3o%20%E2%86%92%20transcri%C3%A7%C3%A3o%20%E2%86%92%20partitura-orange)

---

## Sumário
- [Início rápido](#início-rápido)
- [O que você recebe](#o-que-você-recebe)
- [Como funciona](#como-funciona)
- [Comandos](#comandos)
- [Problemas comuns](#problemas-comuns)
- [Limitações conhecidas](#limitações-conhecidas)
- [Para LLMs e agentes](#para-llms-e-agentes)

---

## Início rápido

**Requisitos:** Windows/Linux, Python **3.12** (3.13+ ainda não tem PyTorch estável), GPU NVIDIA recomendada
(funciona em CPU, mas a separação fica ~20× mais lenta), ~3 GB livres para os modelos.

```bash
git clone https://github.com/MarcosBrendonDePaula/partitura-bateria.git
cd partitura-bateria

python -m venv .venv            # no Windows, se tiver várias versões: py -3.12 -m venv .venv
# ative:  Windows -> .venv\Scripts\activate     Linux/macOS -> source .venv/bin/activate

# PyTorch com CUDA (troque cu126 pela sua versão, ou omita --index-url para CPU)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

python gerar.py caminho/da/musica.mp3
```

Na primeira execução os modelos de separação (~2 GB) são baixados para `modelos/`.

Já tem **só a bateria** gravada (sem a música)? Pule a separação:
```bash
python gerar.py bateria.wav --so-bateria
```

---

## O que você recebe

Tudo em `partituras/`:

| Arquivo | Para quê |
|---|---|
| `<nome>_bateria_limpo.mid` | **MIDI recomendado** — abre no MuseScore, em DAWs ou no player do sistema |
| `<nome>_bateria.mid` | MIDI bruto (sem a limpeza por padrões) |
| `<nome>_bateria*.json` | as notas com tempo, força, peça, função do prato, kit detectado |
| `<nome>_padroes.md` | relatório: grooves encontrados, viradas/quebras de padrão com o minuto |

E as páginas:

| Página | Como abrir | O que faz |
|---|---|---|
| `partitura.html` | duplo clique (funciona direto do disco) | partitura sincronizada com o áudio, cursor, ♩ = BPM, clique num compasso para pular |
| `player.html` | `abrir_player.bat` (precisa de servidor local) | mixer das trilhas separadas (voz, baixo, guitarra, bateria, peças da bateria) com mute/solo |

O MIDI segue o andamento real da gravação (mapa de tempo por batida): coloque-o numa DAW junto com o MP3, ambos
começando em 0, e eles batem.

---

## Como funciona

```
áudio ─► separar.py ──► bateria ──► DrumSep ──► bumbo · caixa · tons · chimbal · ride · crash
              │                                          │
              └ voz, baixo, guitarra, piano, outros      ▼
                                              transcrever.py
                                   ataques ─► kit.py (quantos tons? chimbal aberto?)
                                           ─► regras físicas (2 mãos, 1 pé, flams, vazamentos)
                                           ─► perfil.py (estuda o som de cada peça desta música)
                                           ─► grade de tempo (BPM, tempo 1, refinamento)
                                           ─► quantização tempo a tempo
                                           ─► regras dos pratos (condução × ataque)
                                                         │
                                                         ▼
                                                  padroes.py ─► partitura.html / MIDI
```

**Separação** — ensemble de modelos abertos: BS-RoFormer + MelBand RoFormer (voz), htdemucs_ft/htdemucs_6s
(instrumentos), média com um modelo MDX para a bateria, e **DrumSep** para dividir a bateria em 6 peças.

**Transcrição** — o que o sistema decide sozinho, para cada música:

- **Kit**: quantos tons existem (picos de altura medidos com YIN, validados por alternância nas viradas),
  se há chimbal aberto (batidas que soam bem mais longas que o normal), ride/cúpula, quantos crashes.
- **Perfil de timbre**: aprende a "impressão digital" de frequências de cada peça a partir das batidas mais
  claras da própria música e confere cada batida contra ela (corrige tons trocados, remove ecos).
- **Regras físicas**: no máximo 2 peças de mão ao mesmo tempo; bumbo não repete a < 60 ms; flams viram uma nota;
  vazamento chimbal↔ride é descartado; ataques quase simultâneos viram acorde.
- **Tempo**: BPM e grade por batida; testa metade/dobro do andamento; acha o tempo 1 pelo backbeat (caixa no
  2 e 4) e pelos crashes; corrige pulos do beat tracker; puxa a grade para onde o baterista realmente tocou.
- **Quantização**: cada tempo escolhe sua divisão — semicolcheia, tercina, sextina ou fusa — só usando as
  complexas quando há evidência.
- **Variações**: dentro de cada peça, agrupa os sons parecidos e só aceita uma variação se o **ritmo confirmar**
  (alternância acima do acaso ou posição no compasso diferente) e a diferença não for só a força da batida.
  Assim encontra ghost notes, aro, cross-stick, cúpula, splash/china, crash 2, chimbal aberto.
- **Pratos**: crash precisa de apoio (bumbo/caixa) ou ser forte; a condução é unificada por compasso; cada
  batida é marcada como **condução** ou **ataque**.

**Padrões** — agrupa compassos parecidos em grooves, aponta quebras (viradas), remove notas fracas fora do
padrão e completa a condução que a detecção perdeu (versão `_limpo`).

**Partitura** — notação como em apostila de bateria: duas vozes (mãos ↑, pés ↓), notas ligadas por tempo,
pausas, quiálteras, sinal de repetição de compasso (%), acento nos ataques de crash, ♩ = BPM.

---

## Comandos

| Comando | O que faz |
|---|---|
| `python gerar.py musica.mp3 [--nome x]` | **tudo**: separa, transcreve, verifica padrões, atualiza a lista |
| `python gerar.py bateria.wav --so-bateria` | idem, para áudio que já é só bateria |
| `python gerar.py x.mp3 --tons 4` | informa quantos tons a bateria tem (quando você sabe e a detecção errou) |
| `python separar.py musicas/x.mp3` | só a separação → `separado/melhor/x/` |
| `python bateria_direta.py bateria.wav x` | só o DrumSep num áudio de bateria → `separado/direto/x/` |
| `python transcrever.py x` / `--direto x` | só a transcrição → `partituras/x_bateria.*` |
| `python padroes.py x` (ou `x_direto`) | só o verificador de padrões → `_limpo` + relatório |
| `python gerar_lista.py` | atualiza `faixas.js` e os `.js` que as páginas leem |
| `python medir.py [nomes...]` | qualidade da grade: erro (ms) entre ataque real e posição na partitura |

Rodar uma etapa de novo só refaz aquela etapa — útil ao ajustar parâmetros.

---

## Problemas comuns

| Sintoma | Causa / solução |
|---|---|
| `torch` sem CUDA, separação muito lenta | instale o PyTorch pelo índice da NVIDIA (veja Início rápido); confira com `python -c "import torch;print(torch.cuda.is_available())"` |
| aviso do `onnxruntime` sobre `cublas64_13.dll` | inofensivo: um modelo MDX roda em CPU; o resultado é o mesmo, só mais lento |
| `pip` instalou outro `torch` por cima | reinstale o `torch` com `--force-reinstall` e o `--index-url` da sua CUDA |
| `PermissionError` ao salvar `.mid` | o arquivo está aberto (ex.: MuseScore); o sistema salva como `_novo.mid` |
| `partitura.html` em branco | rode `python gerar_lista.py`; recarregue com Ctrl+F5 |
| `player.html` não toca | precisa de servidor local: use `abrir_player.bat` ou `python -m http.server` |
| BPM pela metade/dobro | o sistema escolhe pela música; grooves half-time podem confundir — veja `<nome>_padroes.md` |

---

## Limitações conhecidas

- Compasso assumido **4/4**.
- Tons afinados muito próximos, bateria eletrônica, octobans ou timbales podem ser juntados pelo separador;
  nesses casos informe a quantidade com `--tons N`.
- O DrumSep separa só 3 tipos de prato (chimbal, ride, crash): **splash, china, cowbell** caem dentro deles.
- **Chimbal com o pé** não é detectado; chimbal aberto é detectado de forma conservadora.
- Sem partitura de referência não há medida de **acerto** — só de encaixe na grade (`medir.py`).
- O sistema aprende **cada música** (kit e timbres), mas não acumula conhecimento entre músicas.

---

## Para LLMs e agentes

Esta seção é para quem vai **ler ou modificar o código** (pessoa ou modelo).

### Mapa do código
| Arquivo | Responsabilidade | Funções principais |
|---|---|---|
| `gerar.py` | ponto de entrada; orquestra as etapas | `main` |
| `separar.py` | separação por ensemble + DrumSep | `processar(mp3)`, `rodar(modelo, entrada, tmp)` |
| `bateria_direta.py` | DrumSep em áudio que já é bateria | `processar(src, nome)` |
| `transcrever.py` | ataques → notas → MIDI/JSON | `processar(nome, origem)`, `detectar_ataques`, `limpar_ataques`, `escolher_grade`, `corrigir_fase`, `refinar_grade`, `montar_notas`, `regras_pratos`, `gerar_midi` |
| `kit.py` | quantas peças há em cada trilha | `agrupar(trilha, y, ataques)`, `tons_por_picos`, `validar_alternancia`, `chimbal_aberto`, tabela `GM` |
| `variacoes.py` | descobre variações de cada peça (som + ritmo) | `descobrir(notas, kit)` |
| `perfil.py` | timbre de cada peça desta música | `aprender(y, ataques)`, `conferir(y, ataques, modelos, notas_kit)` |
| `padroes.py` | grooves, quebras, limpeza | `processar(rotulo)` |
| `medir.py` | métrica de encaixe na grade | `medir(rotulo)` |
| `gerar_lista.py` | gera `faixas.js` e `partituras/*.js` (lidos por `<script>`, funcionam em `file://`) | — (roda ao importar) |
| `partitura.html` | renderização em canvas + sincronia com `<audio>` | `desenharTempo`, `desenharCompasso`, `batidaEm`, `tempoDe` |
| `player.html` | mixer Web Audio das trilhas | — |

### Estrutura de dados
Um **ataque** (interno) é a tupla `(peca, nota_gm, tempo_s, forca_0a1)`.

Uma **nota** no JSON:
```json
{"peca": "snare", "nota": 38, "tempo": 12.3456, "batida": 25.75, "forca": 0.82,
 "div": 4, "flam": true, "ghost": true, "funcao": "ataque", "inferida": true,
 "som": [altura_semitons, brilho_semitons, decaimento]}
```
- `batida`: posição em tempos desde o início da grade (`batida // 4` = compasso, 4/4).
- `div`: divisão do tempo usada na quantização (4, 3, 6 ou 8).
- `tempo`: instante real em segundos (`null` em notas `inferida` pelo verificador de padrões).
- `flam`, `ghost`, `funcao`, `inferida`, `som`: opcionais.
- Correções manuais opcionais em `kits/<rotulo>.json` (`tons`, `remover`, `juntar`, `renomear`) são aplicadas
  automaticamente pelo `transcrever.py`; o padrão é o sistema decidir sozinho.

O JSON também tem `grade` (instante de cada batida, em s), `bpm`, `kit` (`peça → {nota, y, x}` usado pela
partitura), `kit_descricao`, `perfil`, `conducao`, e no `_limpo` também `compassos` (`igual|variação|QUEBRA`).

Nomes de peça: `kick`, `snare`, `tom1..tomN` (agudo→grave), `hh_fechado`, `hh_aberto`, `ride`, `ride_cupula`,
`crash1`, `crash2`.

### Pastas
```
musicas/            entradas (mp3)                         ┐
MUSICASVS_DIRETO/   entradas só-bateria                    │
separado/melhor/x/  trilhas + bateria/<peça>.wav           │ ignoradas pelo git
separado/direto/x/  drums.wav + bateria/<peça>.wav         │ (direitos autorais/tamanho)
partituras/         saídas (.mid .json .js .md)            │
modelos/            pesos baixados                         ┘
```

### Regras do projeto
- **Nunca versionar áudio, PDFs, modelos ou saídas** — o `.gitignore` cobre; não use `git add -f` nelas.
- Os scripts usam **caminhos relativos à raiz** do projeto: rode-os da raiz (o `gerar.py` já faz `chdir`).
- Mudou algo na transcrição? Rode de novo e compare com `python medir.py` antes e depois; e confira a
  plausibilidade musical (crash no tempo 1 ou antecipado, condução num prato por compasso, caixa no 2 e 4).
  Encaixe menor na grade **não prova** acerto.
- Regras novas devem ser **gerais de bateria** (física, notação, estilo), nunca ajustadas a uma música específica.
- Depois de transcrever, rode `padroes.py` e `gerar_lista.py` para a partitura refletir a mudança.

---

## Aviso

Use o sistema apenas com áudio que você tem direito de usar. O repositório não contém nem deve conter músicas,
partituras transcritas ou apostilas de terceiros.

## Segunda opinião: ADTOF (opcional)

`python comparar_adtof.py [rotulo ...]` roda o modelo [ADTOF](https://github.com/MZehren/ADTOF), treinado só para bateria, e mostra por classe (bumbo, caixa, chimbal, tons, pratos) quanto ele concorda com a nossa transcrição.

Instalação no Windows: o madmom precisa ser compilado. Rode o `vcvars64.bat` do Visual Studio antes, depois:

```
pip install --no-build-isolation git+https://github.com/CPJKU/madmom.git
pip install git+https://github.com/MZehren/ADTOF.git tf_keras
```

O script já define `TF_USE_LEGACY_KERAS=True`.

## Estudar ritmos (na partitura)

O botão **🥁 Estudar ritmos** em `partitura.html` lista os ritmos (grooves) e as viradas que `padroes.py` encontrou sozinho. Eles ficam em `ritmos` e `viradas` no JSON `_limpo`.

Para cada ritmo:

- **Passos:** primeiro só o bumbo, depois + caixa, + condução (chimbal ou ride), + tons e pratos, + ghost notes. Cada passo toca só as faixas separadas dessas peças.
- **Loop** do compasso que melhor representa o ritmo, com velocidade de 50% a 100% e metrônomo.
- **Contador de voltas,** com sugestão de quando acelerar ou passar ao próximo passo.
- **Lista dos compassos** onde o ritmo aparece. Clicar num deles toca aquele trecho na música.

O áudio do estudo é gerado por `estudo_audio.py`, que o `gerar.py` já chama. Ele gera um clipe para cada passo em cada velocidade (50, 75, 90 e 100%), em `partituras/estudo/<rotulo>/*.js` (base64, funciona em `file://`).

- **Velocidade sem mudar a afinação:** a bateria é recortada em cada batida e recolocada mais espaçada; a música é esticada por phase vocoder.
- **Reprodução:** a página toca tudo pelo Web Audio num relógio só. O loop é exato, e a música e o metrônomo são agendados nesse mesmo relógio, então não saem do tempo.
