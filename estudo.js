// ---------- estudo: ritmos separados, passo a passo ----------
// Usa os ritmos (grooves) e viradas que padroes.py encontrou sozinho na música.
// Cada passo acrescenta peças: bumbo -> + caixa -> + condução -> + tons/pratos -> + ghost notes,
// tocando só as faixas separadas dessas peças, em loop, com velocidade e metrônomo.
const TRILHA = p => p === 'kick' ? 'kick' : /^(snare|caixa|ghost)/.test(p) ? 'snare' : p.startsWith('hh') ? 'hh'
  : p.startsWith('ride') ? 'ride' : /^(crash|splash|china)/.test(p) ? 'crash' : 'toms';
const NOME_TRILHA = { kick: 'bumbo', snare: 'caixa', hh: 'chimbal', ride: 'ride', crash: 'pratos de ataque', toms: 'tons' };
let est = null, eAudios = {}, eTocando = false, eVoltas = 0, eUltBatida = null, actx = null;

function montarEstudo() {
  eParar(); est = null; $('#ePainel').hidden = true;
  const L = $('#eLista'); L.innerHTML = '';
  const itens = (dados.ritmos || []).map(r => ({ ...r, titulo: `Ritmo ${r.letra}`, sub: `${r.compassos.length} compassos`, comps: [r.exemplo] }))
    .concat((dados.viradas || []).filter(v => v.compassos.length <= 4).map((v, i) => ({ ...v, titulo: `Virada ${i + 1}`,
      sub: `comp. ${v.compassos[0] + 1}${v.compassos.length > 1 ? '–' + (v.compassos.at(-1) + 1) : ''}`, comps: v.compassos })));
  if (!itens.length) { L.textContent = 'Nenhum ritmo encontrado (escolha a versão "limpa").'; return; }
  for (const it of itens) {
    const b = document.createElement('button'); b.innerHTML = `${it.titulo} <small>(${it.sub})</small>`;
    b.onclick = () => { [...L.children].forEach(x => x.classList.remove('on')); b.classList.add('on'); escolherItem(it); };
    L.appendChild(b);
  }
}

function escolherItem(it) {
  eParar();
  const comps = new Set(it.comps);
  const notas = dados.notas.filter(n => comps.has(Math.floor(n.batida / 4)));
  const tem = new Set(notas.map(n => TRILHA(n.peca)));
  const etapas = [['kick'], ['snare'], ['hh', 'ride'], ['toms', 'crash']];
  const passos = []; let acc = [];
  for (const e of etapas) {
    const novo = e.filter(t => tem.has(t)); if (!novo.length) continue;
    acc = acc.concat(novo);
    passos.push({ trilhas: [...acc], novo, ghost: false });
  }
  const temGhost = notas.some(n => n.ghost);
  if (temGhost) passos.push({ trilhas: [...acc], novo: [], ghost: true });
  passos.forEach((p, i) => p.nome = `${i + 1}. ` + (i === 0 ? 'Só ' : '+ ') +
    (p.ghost ? 'ghost notes' : p.novo.map(t => NOME_TRILHA[t]).join(' e ')) +
    (i === passos.length - 1 && passos.length > 1 ? '  (completo)' : ''));
  est = { it, notas, passos, passo: 0, temGhost };
  $('#ePainel').hidden = false; $('#eTitulo').textContent = it.titulo;
  const P = $('#ePassos'); P.innerHTML = '';
  passos.forEach((p, i) => {
    const b = document.createElement('button'); b.textContent = p.nome;
    b.onclick = () => irPasso(i); P.appendChild(b);
  });
  const lista = it.letra ? it.compassos : it.comps;
  $('#eOnde').innerHTML = 'Aparece nos compassos (clique para ouvir na música): ' +
    lista.map(c => `<span data-c="${c}">${c + 1}</span>`).join('');
  $('#eOnde').querySelectorAll('span').forEach(s => s.onclick = () => { eParar(); irPara(tempoDe(+s.dataset.c * 4)); tocar(); });
  carregarTrilhas(); irPasso(0);
}

function irPasso(i) {
  est.passo = i; eVoltas = 0;
  [...$('#ePassos').children].forEach((b, j) => b.classList.toggle('on', j === i));
  aplicarVolumes(); desenharEstudo(); statusEstudo();
}

function notasDoPasso() {
  const p = est.passos[est.passo];
  return est.notas.filter(n => p.trilhas.includes(TRILHA(n.peca)) && (!n.ghost || p.ghost || !est.temGhost));
}

function carregarTrilhas() {
  Object.values(eAudios).forEach(a => { a.pause(); a.src = ''; }); eAudios = {};
  const base = (dados.audio_drums || `separado/melhor/${sel.value}/drums.wav`).replace(/drums\.wav$/, 'bateria/');
  for (const t of ['kick', 'snare', 'hh', 'ride', 'crash', 'toms']) {
    const a = new Audio(base + t + '.wav'); a.preload = 'auto'; a.preservesPitch = true; eAudios[t] = a;
  }
  if (dados.audio_mix) { const m = new Audio(dados.audio_mix); m.preload = 'auto'; m.preservesPitch = true; eAudios.mix = m; }
}
let eFade = 1;   // 0..1: suaviza a saída e a entrada de cada volta (sem corte seco)
function aplicarVolumes() {
  if (!est) return;
  const p = est.passos[est.passo];
  for (const [t, a] of Object.entries(eAudios))
    a.volume = eFade * (t === 'mix' ? ($('#eMusica').checked ? 0.5 : 0) : (p.trilhas.includes(t) ? 1 : 0));
}

function eTocar() {
  if (!est) return;
  parar();                                   // pausa o player principal
  const vel = +$('#eVel').value;
  for (const a of Object.values(eAudios)) a.playbackRate = vel;
  aplicarVolumes(); eTocando = true; $('#eTocar').textContent = '❚❚ Parar';
  reiniciar();
}
// volta ao início do trecho sem cortes: pausa tudo, posiciona, espera TODAS as faixas
// ficarem prontas e só então toca junto (posicionar faixas tocando é o que corta o som)
let eReiniciando = false, eAjustado = false;
async function reiniciar() {
  eReiniciando = true; eUltBatida = null; eAjustado = false;
  const faixas = Object.values(eAudios);
  faixas.forEach(a => a.pause());
  await Promise.all(faixas.map(a => new Promise(ok => {
    const fim = () => { a.removeEventListener('seeked', fim); ok(); };
    a.addEventListener('seeked', fim); setTimeout(fim, 400);
    a.currentTime = Math.max(0, est.it.inicio - 0.03);   // começa um tiquinho antes: não corta o 1º ataque
  })));
  if (eTocando) await Promise.all(faixas.map(a => a.play().catch(() => {})));
  eReiniciando = false;
}
function eParar() {
  Object.values(eAudios).forEach(a => a.pause());
  eTocando = false; $('#eTocar').textContent = '▶ Tocar em loop';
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
  if (!eTocando || !est || eReiniciando) return;
  const ref = eAudios.kick, t = ref.currentTime;
  if (t >= est.it.fim || ref.ended) {
    eVoltas++; statusEstudo(); eFade = 0; aplicarVolumes(); reiniciar(); return;
  }
  // fade de 60 ms no fim e de 40 ms no começo da volta (em tempo de áudio)
  const novoFade = Math.max(0, Math.min(1, (est.it.fim - t) / 0.06, (t - est.it.inicio + 0.03) / 0.04));
  if (Math.abs(novoFade - eFade) > 0.02) { eFade = novoFade; aplicarVolumes(); }
  const b = Math.floor(batidaEm(t) + 0.02);
  if ($('#eMetro').checked && eUltBatida !== null && b !== eUltBatida) bip(b % 4 === 0);
  eUltBatida = b;
  // só corrige uma faixa se ela se perdeu de verdade (> 150 ms), e no máximo uma vez por volta
  if (!eAjustado && Object.values(eAudios).some(a => Math.abs(a.currentTime - t) > 0.15)) {
    eAjustado = true;
    for (const a of Object.values(eAudios)) if (a !== ref && Math.abs(a.currentTime - t) > 0.15) a.currentTime = t;
  }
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
$('#eVel').onchange = () => { for (const a of Object.values(eAudios)) a.playbackRate = +$('#eVel').value; eVoltas = 0; statusEstudo(); if (eTocando) reiniciar(); };
$('#eMusica').onchange = aplicarVolumes;
(function loopE() { tickEstudo(); requestAnimationFrame(loopE); })();
