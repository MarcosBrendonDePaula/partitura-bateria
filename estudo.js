// ---------- estudo: ritmos separados, passo a passo ----------
// Usa os ritmos (grooves) e viradas que padroes.py encontrou sozinho na música.
// estudo_audio.py gera, para cada passo e velocidade, o clipe já mixado (base64 em .js, funciona em file://).
// Aqui tudo toca pelo Web Audio num relógio só: o loop é exato (sem emenda), e a música e o
// metrônomo são agendados no mesmo relógio -> nunca saem do tempo.
let est = null, eTocando = false, actx = null;
let eFonte = null, eFonteMus = null, eGanhoMus = null, eT0 = 0, eDur = 1, eVel = 0.75;
let eProxClique = null, eVoltasVistas = 0;
const eCache = {};

const ctxAudio = () => (actx ||= new (window.AudioContext || window.webkitAudioContext)());

function montarEstudo() {
  eParar(); est = null; $('#ePainel').hidden = true;
  const L = $('#eLista'); L.innerHTML = '';
  const itens = (dados.ritmos || []).filter(r => r.estudo_js).map(r => ({ ...r, titulo: `Ritmo ${r.letra}`, sub: `${r.compassos.length} compassos`, comps: [r.exemplo] }))
    .concat((dados.viradas || []).filter(v => v.estudo_js).map((v, i) => ({ ...v, titulo: `Virada ${i + 1}`,
      sub: `comp. ${v.compassos[0] + 1}${v.compassos.length > 1 ? '–' + (v.compassos.at(-1) + 1) : ''}`, comps: v.compassos })));
  if (!itens.length) {
    L.innerHTML = 'Nenhum ritmo com áudio de estudo. Escolha a versão "limpa" ou rode <code>python estudo_audio.py ' + sel.value + '</code>.';
    return;
  }
  for (const it of itens) {
    const b = document.createElement('button'); b.innerHTML = `${it.titulo} <small>(${it.sub})</small>`;
    b.onclick = () => { [...L.children].forEach(x => x.classList.remove('on')); b.classList.add('on'); escolherItem(it); };
    L.appendChild(b);
  }
}

function carregarScript(url, chave) {
  return new Promise((ok, erro) => {
    if (window.ESTUDO?.[chave]) return ok();
    const s = document.createElement('script'); s.src = url;
    s.onload = ok; s.onerror = () => erro(new Error(url)); document.head.appendChild(s);
  });
}
async function buffer(b64, id) {
  if (eCache[id]) return eCache[id];
  const bin = atob(b64), u = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
  return (eCache[id] = await ctxAudio().decodeAudioData(u.buffer));
}
async function buffersAtuais() {
  const it = est.it, d = window.ESTUDO[it.estudo_chave][String(eVel)];
  const id = `${it.estudo_chave}|${eVel}`;
  return {
    som: await buffer(d.passos[est.passo], `${id}|${est.passo}`),
    mus: d.musica ? await buffer(d.musica, `${id}|m`) : null,
  };
}

async function escolherItem(it) {
  eParar();
  const comps = new Set(it.comps);
  est = { it, notas: dados.notas.filter(n => comps.has(Math.floor(n.batida / 4))), passos: it.passos, passo: 0 };
  est.temGhost = est.notas.some(n => n.ghost);
  $('#ePainel').hidden = false; $('#eTitulo').textContent = it.titulo;
  const P = $('#ePassos'); P.innerHTML = '';
  it.passos.forEach((p, i) => {
    const b = document.createElement('button'); b.textContent = p.nome;
    b.onclick = () => irPasso(i); P.appendChild(b);
  });
  const lista = it.letra ? it.compassos : it.comps;
  $('#eOnde').innerHTML = 'Aparece nos compassos (clique para ouvir na música): ' +
    lista.map(c => `<span data-c="${c}">${c + 1}</span>`).join('');
  $('#eOnde').querySelectorAll('span').forEach(s => s.onclick = () => { eParar(); irPara(tempoDe(+s.dataset.c * 4)); tocar(); });
  $('#eMusica').disabled = !it.tem_musica;
  $('#eTocar').disabled = true; $('#eStatus').textContent = 'carregando áudio…';
  try { await carregarScript(it.estudo_js, it.estudo_chave); }
  catch { $('#eStatus').textContent = 'Áudio de estudo não encontrado: rode python estudo_audio.py ' + sel.value; return; }
  $('#eTocar').disabled = false;
  irPasso(0);
}

// fase atual do loop (segundos dentro do clipe tocado)
const fase = (t = ctxAudio().currentTime) => (((t - eT0) % eDur) + eDur) % eDur;

async function irPasso(i) {
  est.passo = i; eVoltasVistas = 0;
  [...$('#ePassos').children].forEach((b, j) => b.classList.toggle('on', j === i));
  desenharEstudo(); statusEstudo(0);
  if (!eTocando) return;
  // troca de passo sem parar: a nova fonte entra exatamente na mesma posição do loop
  const { som } = await buffersAtuais(), ctx = ctxAudio(), quando = ctx.currentTime + 0.03;
  const nova = fonte(som, ctx.destination);
  nova.start(quando, fase(quando));
  eFonte?.stop(quando); eFonte = nova;
}

function fonte(buf, destino) {
  const s = ctxAudio().createBufferSource(); s.buffer = buf; s.loop = true; s.connect(destino); return s;
}

async function eTocar() {
  if (!est) return;
  parar();                                   // pausa o player principal
  const ctx = ctxAudio(); ctx.resume();
  eVel = +$('#eVel').value;
  $('#eStatus').textContent = 'preparando…';
  const { som, mus } = await buffersAtuais();
  pararFontes();
  eDur = som.duration; eT0 = ctx.currentTime + 0.12;
  eFonte = fonte(som, ctx.destination); eFonte.start(eT0);
  if (mus) {
    eGanhoMus = ctx.createGain(); eGanhoMus.connect(ctx.destination); volumes();
    eFonteMus = fonte(mus, eGanhoMus); eFonteMus.loopEnd = eDur; eFonteMus.start(eT0);
  }
  eTocando = true; eProxClique = null; eVoltasVistas = 0; $('#eTocar').textContent = '❚❚ Parar';
  statusEstudo(0);
}
function pararFontes() {
  try { eFonte?.stop(); } catch {} try { eFonteMus?.stop(); } catch {}
  eFonte = eFonteMus = null;
}
function eParar() {
  pararFontes();
  eTocando = false; const b = $('#eTocar'); if (b) b.textContent = '▶ Tocar em loop';
}
function volumes() {
  if (eGanhoMus) eGanhoMus.gain.value = $('#eMusica').checked ? 0.6 : 0;
}

// metrônomo agendado no relógio do áudio (sem atraso de tela)
function cliques() {
  const it = est.it, gr = dados.grade, ctx = ctxAudio();
  const batidas = [];
  for (let i = 0; i < gr.length; i++)
    if (gr[i] >= it.clipe_inicio && gr[i] < it.clipe_inicio + it.clipe_dur) batidas.push({ o: (gr[i] - it.clipe_inicio) / eVel, forte: i % 4 === 0 });
  if (!batidas.length) return;
  const ate = ctx.currentTime + 0.2;
  eProxClique ||= { volta: Math.max(0, Math.floor((ctx.currentTime - eT0) / eDur)), k: 0 };
  for (;;) {
    const { volta, k } = eProxClique, b = batidas[k];
    const t = eT0 + volta * eDur + b.o;
    if (t > ate) break;
    if (t >= ctx.currentTime - 0.01 && $('#eMetro').checked) bip(t, b.forte);
    eProxClique = k + 1 < batidas.length ? { volta, k: k + 1 } : { volta: volta + 1, k: 0 };
  }
}
function bip(quando, forte) {
  const ctx = ctxAudio(), o = ctx.createOscillator(), v = ctx.createGain();
  o.frequency.value = forte ? 1500 : 1000;
  v.gain.setValueAtTime(0.25, quando); v.gain.exponentialRampToValueAtTime(0.001, quando + 0.05);
  o.connect(v).connect(ctx.destination); o.start(quando); o.stop(quando + 0.06);
}

function statusEstudo(voltas) {
  if (!est) return;
  const vel = +$('#eVel').value;
  let dica = `${voltas} voltas a ${Math.round(vel * 100)}% (~${Math.round(dados.bpm * vel)} BPM).`;
  if (voltas >= 4 && vel < 1) dica += ' Está firme? Aumente a velocidade.';
  else if (voltas >= 4 && est.passo < est.passos.length - 1) dica += ' Pronto para o próximo passo.';
  else if (voltas >= 4) dica += ' Ritmo completo na velocidade real. Agora tente com a música.';
  $('#eStatus').textContent = dica;
}

function tickEstudo() {
  if (!eTocando || !est || !actx) return;
  const agoraCtx = actx.currentTime;
  if (agoraCtx < eT0) return;
  cliques();
  const voltas = Math.floor((agoraCtx - eT0) / eDur);
  if (voltas !== eVoltasVistas) { eVoltasVistas = voltas; statusEstudo(voltas); }
  desenharEstudo(est.it.clipe_inicio + fase(agoraCtx) * eVel);   // tempo na música
}

function desenharEstudo(t) {
  const cE = $('#cvE'), W = Math.min(520, innerWidth - 40), comps = est.it.comps;
  const porLinha = Math.min(2, comps.length), linhas = Math.ceil(comps.length / porLinha);
  const H = 40 + linhas * ALT_SIS, dpr = devicePixelRatio || 1;
  if (cE.width !== W * dpr || cE.height !== H * dpr) {
    cE.width = W * dpr; cE.height = H * dpr; cE.style.width = W + 'px'; cE.style.height = H + 'px';
  }
  const gSalvo = g, lSalvo = larguraComp;      // reaproveita o desenho da partitura principal
  g = cE.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.fillStyle = '#fffdf8'; g.fillRect(0, 0, W, H);
  larguraComp = (W - 40) / porLinha;
  const p = est.passos[est.passo];
  const notas = est.notas.filter(n => p.trilhas.includes(TRILHA(n.peca)) && (!n.ghost || p.ghost || !est.temGhost));
  comps.forEach((c, i) => {
    const x = 30 + (i % porLinha) * larguraComp, y = 40 + Math.floor(i / porLinha) * ALT_SIS;
    g.strokeStyle = '#bdb6a6'; g.lineWidth = 1;
    for (let l = 0; l < 5; l++) { g.beginPath(); g.moveTo(x, y + l * ESP); g.lineTo(x + larguraComp, y + l * ESP); g.stroke(); }
    g.strokeStyle = '#555'; g.beginPath(); g.moveTo(x + larguraComp, y); g.lineTo(x + larguraComp, y + 4 * ESP); g.stroke();
    g.fillStyle = '#999'; g.font = '10px system-ui'; g.fillText(c + 1, x, y - 2 * ESP - 4);
    try { desenharCompasso(notas.filter(n => Math.floor(n.batida / 4) === c), c, x, y); } catch (e) { console.error(e); }
    if (t !== undefined) {
      const b = batidaEm(t);
      if (Math.floor(b / 4) === c) { g.fillStyle = '#e07a1f'; g.fillRect(xNota(b, x) - 1, y - 3 * ESP, 2, 9 * ESP); }
    }
  });
  g = gSalvo; larguraComp = lSalvo;
}
const TRILHA = p => p === 'kick' ? 'kick' : /^(snare|caixa|ghost)/.test(p) ? 'snare' : p.startsWith('hh') ? 'hh'
  : p.startsWith('ride') ? 'ride' : /^(crash|splash|china)/.test(p) ? 'crash' : 'toms';

$('#abrirEstudo').onclick = () => { $('#estudo').hidden = false; };
$('#fecharEstudo').onclick = () => { eParar(); $('#estudo').hidden = true; };
$('#eTocar').onclick = () => eTocando ? eParar() : eTocar();
$('#eVel').onchange = () => { if (eTocando) eTocar(); else statusEstudo(0); };
$('#eMusica').onchange = volumes;
(function loopE() { tickEstudo(); requestAnimationFrame(loopE); })();
