// ---------- estudo: ritmos separados, passo a passo ----------
// Usa os ritmos (grooves) e viradas que padroes.py encontrou sozinho na música.
// estudo_audio.py gera um clipe pronto por passo (só as peças daquele passo, já misturadas),
// com a emenda suavizada; aqui ele toca com loop nativo do navegador -> sem corte, sem recarregar.
let est = null, eSom = null, eMus = null, eTocando = false, eVoltas = 0, eUltBatida = null, eUltT = 0, actx = null;

function montarEstudo() {
  eParar(); est = null; $('#ePainel').hidden = true;
  const L = $('#eLista'); L.innerHTML = '';
  const itens = (dados.ritmos || []).filter(r => r.passos).map(r => ({ ...r, titulo: `Ritmo ${r.letra}`, sub: `${r.compassos.length} compassos`, comps: [r.exemplo] }))
    .concat((dados.viradas || []).filter(v => v.passos).map((v, i) => ({ ...v, titulo: `Virada ${i + 1}`,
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

function escolherItem(it) {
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
  if (eMus) { eMus.pause(); eMus.src = ''; }
  eMus = it.audio_musica ? novoAudio(it.audio_musica) : null;
  $('#eMusica').disabled = !eMus;
  irPasso(0);
}

function novoAudio(url) {
  const a = new Audio(url); a.loop = true; a.preload = 'auto'; a.preservesPitch = true;
  a.playbackRate = +$('#eVel').value; return a;
}

function irPasso(i) {
  const tocava = eTocando, pos = eSom ? eSom.currentTime : 0;
  est.passo = i; eVoltas = 0;
  [...$('#ePassos').children].forEach((b, j) => b.classList.toggle('on', j === i));
  if (eSom) { eSom.pause(); eSom.src = ''; }
  eSom = novoAudio(est.passos[i].audio);
  volumes();
  if (tocava) { eSom.currentTime = pos; eSom.play().catch(() => {}); }   // troca de passo sem parar
  desenharEstudo(); statusEstudo();
}

const TRILHA = p => p === 'kick' ? 'kick' : /^(snare|caixa|ghost)/.test(p) ? 'snare' : p.startsWith('hh') ? 'hh'
  : p.startsWith('ride') ? 'ride' : /^(crash|splash|china)/.test(p) ? 'crash' : 'toms';
function notasDoPasso() {
  const p = est.passos[est.passo];
  return est.notas.filter(n => p.trilhas.includes(TRILHA(n.peca)) && (!n.ghost || p.ghost || !est.temGhost));
}

function volumes() {
  if (eMus) eMus.volume = $('#eMusica').checked ? 0.6 : 0;
}

function eTocar() {
  if (!est || !eSom) return;
  parar();                                   // pausa o player principal
  eSom.currentTime = 0; eSom.play().catch(() => {});
  if (eMus) { eMus.currentTime = 0; eMus.play().catch(() => {}); }
  eTocando = true; eUltBatida = null; eUltT = 0; $('#eTocar').textContent = '❚❚ Parar';
}
function eParar() {
  eSom?.pause(); eMus?.pause();
  eTocando = false; const b = $('#eTocar'); if (b) b.textContent = '▶ Tocar em loop';
}
function bip(forte) {
  actx ||= new (window.AudioContext || window.webkitAudioContext)();
  const o = actx.createOscillator(), v = actx.createGain();
  o.frequency.value = forte ? 1500 : 1000; v.gain.setValueAtTime(0.25, actx.currentTime);
  v.gain.exponentialRampToValueAtTime(0.001, actx.currentTime + 0.05);
  o.connect(v).connect(actx.destination); o.start(); o.stop(actx.currentTime + 0.06);
}
function statusEstudo() {
  if (!est) return;
  const vel = +$('#eVel').value;
  let dica = `${eVoltas} voltas a ${Math.round(vel * 100)}% (~${Math.round(dados.bpm * vel)} BPM).`;
  if (eVoltas >= 4 && vel < 1) dica += ' Está firme? Aumente a velocidade.';
  else if (eVoltas >= 4 && est.passo < est.passos.length - 1) dica += ' Pronto para o próximo passo.';
  else if (eVoltas >= 4) dica += ' Ritmo completo na velocidade real. Agora tente com a música.';
  $('#eStatus').textContent = dica;
}
function tickEstudo() {
  if (!eTocando || !est || !eSom) return;
  const tc = eSom.currentTime;
  if (tc < eUltT - 0.2) {                    // o loop deu a volta
    eVoltas++; statusEstudo(); eUltBatida = null;
    if (eMus && Math.abs(eMus.currentTime - tc) > 0.08) eMus.currentTime = tc;
  }
  eUltT = tc;
  const t = est.it.clipe_inicio + tc;        // tempo na música
  const b = Math.floor(batidaEm(t) + 0.02);
  if ($('#eMetro').checked && eUltBatida !== null && b !== eUltBatida) bip(b % 4 === 0);
  eUltBatida = b;
  desenharEstudo(t);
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
  const notas = notasDoPasso();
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

$('#abrirEstudo').onclick = () => { $('#estudo').hidden = false; };
$('#fecharEstudo').onclick = () => { eParar(); $('#estudo').hidden = true; };
$('#eTocar').onclick = () => eTocando ? eParar() : eTocar();
$('#eVel').onchange = () => { [eSom, eMus].forEach(a => a && (a.playbackRate = +$('#eVel').value)); eVoltas = 0; statusEstudo(); };
$('#eMusica').onchange = volumes;
(function loopE() { tickEstudo(); requestAnimationFrame(loopE); })();
