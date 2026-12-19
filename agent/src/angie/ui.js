const feed = document.getElementById('feed');
const sessionSelect = document.getElementById('session-select');
const olderButton = document.getElementById('older');
const memoryMessage = document.getElementById('memory-message');
let events = [];
let selected = null;
let loading = false;
let resetBusy = false;
let lastMemoryRefresh = 0;
let mode = 'journal';
let sessions = [];
let runtime = {};
let memoryState = {};
let resumeBusy = false;
try { if (localStorage.getItem('angie-view') === 'detailed') mode = 'detailed'; } catch (_) { /* Storage may be disabled. */ }

const fmt = value => value == null || value === '' ? '—' : String(value);
const time = value => value ? new Date(value).toLocaleString() : '—';
const json = value => JSON.stringify(value, null, 2);
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = String(text);
  return node;
}
function captureUrl(ref) {
  const match = /^captures\/([0-9a-f]{32})\/(step-[0-9]{6}-(?:input|result)\.png)$/.exec(ref || '');
  return match ? `/captures/${match[1]}/${match[2]}` : null;
}
function addStage(parent, kind, title, value, detail) {
  if (value == null || value === '') return;
  const box = el('div', `stage ${kind}`);
  box.append(el('h3', '', title), el('p', '', value));
  if (detail) box.append(el('small', '', detail));
  parent.append(box);
}
function debugDetails(parent, event) {
  const data = {
    event_id: event.id, schema_version: event.schema_version, session_id: event.session_id,
    observation_model: event.observation_model, decision_model: event.decision_model,
    result_model: event.result_model, raw_model_response: event.raw_model_response,
    proposed_action: event.proposed_action, executed_action: event.executed_action,
    validation_result: event.validation_result,
    bridge_request: event.bridge_request, bridge_response: event.bridge_response,
    frame: event.frame, inference_latency_seconds: event.inference_latency_seconds,
    action_latency_seconds: event.action_latency_seconds, error: event.error,
    discarded_action: event.discarded_action, input_fresh: event.input_fresh,
    pre_action_difference: event.pre_action_difference,
    pre_action_anchor_difference: event.pre_action_anchor_difference,
    animation_tolerated: event.animation_tolerated,
    causal_evidence_eligible: event.causal_evidence_eligible
  };
  const details = el('details');
  details.append(el('summary', '', 'RAW DEBUG DATA'), el('pre', '', json(data)));
  parent.append(details);
}
function captureBlock(ref, at, resultRef, resultAt) {
  const box = el('div', 'capture');
  for (const [label, imageRef, capturedAt] of [['INPUT', ref, at], ['RESULT', resultRef, resultAt]]) {
    const url = captureUrl(imageRef);
    if (!url) continue;
    box.append(el('small', '', label));
    const img = el('img'); img.src = url; img.alt = `${label.toLowerCase()} capture`; img.loading = 'lazy';
    img.addEventListener('click', () => {
      document.getElementById('large-image').src = url;
      document.getElementById('image-dialog').showModal();
    });
    box.append(img);
    box.append(el('small', '', time(capturedAt)));
    box.append(el('small', '', imageRef.split('/').at(-1)));
  }
  if (!box.children.length) box.append(el('small', '', 'No historical capture'));
  return box;
}
function enlarge(url) {
  document.getElementById('large-image').src = url;
  document.getElementById('image-dialog').showModal();
}
function journalCard(event) {
  const card = el('article', 'journal-card');
  const head = el('div', 'journal-header');
  head.append(el('strong', '', `STEP ${fmt(event.step_number)}`), el('span', '', time(event.at)));
  card.append(head);
  const body = el('div', 'journal-body');
  const figure = el('figure', 'journal-image');
  const url = captureUrl(event.capture || event.result_capture);
  if (url) {
    const img = el('img'); img.src = url; img.alt = `Angie's view at step ${fmt(event.step_number)}`; img.loading = 'lazy';
    img.addEventListener('click', () => enlarge(url));
    figure.append(img, el('figcaption', '', 'What Angie saw'));
  } else figure.append(el('div', 'journal-empty', 'Screenshot unavailable'));
  body.append(figure);
  const copy = el('div', 'journal-copy');
  const reasoning = el('section', 'journal-section reasoning');
  reasoning.append(el('h3', '', 'REASONING'),
    el('p', '', event.reasoning || event.decision_model?.reasoning || 'No reasoning recorded.'));
  copy.append(reasoning);
  const output = el('section', 'journal-section output');
  output.append(el('h3', '', 'OUTPUT'));
  const action = event.executed_action || event.discarded_action || event.validated_action || event.decision || event.proposed_action;
  const actionLabel = event.executed_action ? 'Input sent' : event.discarded_action ? 'Discarded' : 'Proposed';
  if (action?.action) output.append(el('div', 'journal-action', `${actionLabel}: ${action.action} · ${fmt(action.frames)} frames${action.purpose ? ` · ${action.purpose}` : ''}`));
  if (action?.commentary) output.append(el('p', 'journal-commentary', action.commentary));
  const result = event.outcome || event.result;
  output.append(el('p', '', result?.summary ? `Outcome: ${result.summary}` : stepStatus(event)));
  copy.append(output);
  body.append(copy);
  card.append(body);
  return card;
}
function stepCard(event) {
  const card = el('article', 'step');
  const head = el('div', 'step-head');
  head.append(el('strong', '', `STEP ${fmt(event.step_number)}  ·  #${event.id}`), el('small', '', time(event.at)));
  card.append(head);
  const body = el('div', 'step-body');
  body.append(captureBlock(event.capture, event.capture_at, event.result_capture, event.result_capture_at));
  const stages = el('div');
  const observation = event.observation;
  addStage(stages, 'observe', 'OBSERVATION', observation?.summary || (observation ? json(observation) : 'Awaiting observation'),
    observation?.screen_type ? `${observation.screen_type} · ${observation.visible_text || 'no visible text transcribed'}` : null);
  if (observation) {
    const structured = el('details');
    structured.append(el('summary', '', 'STRUCTURED OBSERVATION'), el('pre', '', json(observation)));
    stages.append(structured);
  }
  addStage(stages, 'reason', 'REASONING', event.reasoning || event.decision_model?.reasoning,
    event.reasoning ? null : 'No explicit reasoning emitted');
  if (!event.reasoning && !event.decision_model?.reasoning) addStage(stages, 'reason', 'REASONING', 'No explicit reasoning emitted');
  const proposal = event.proposed_action || event.decision;
  if (proposal) addStage(stages, 'act', 'DECISION', `${proposal.action} · ${proposal.frames} frames`, proposal.purpose);
  const executed = event.executed_action;
  if (executed) addStage(stages, 'act', 'INPUT SENT', `${executed.action} · ${executed.frames} frames`, event.bridge_request || null);
  const result = event.result || event.outcome;
  if (result) addStage(stages, 'result', 'RESULT', result.summary || json(result),
    event.result_capture ? `Capture: ${event.result_capture.split('/').at(-1)}` : null);
  else addStage(stages, 'result', 'STATUS', stepStatus(event));
  if (event.memory_recalls?.length) addStage(stages, 'memory', 'MEMORY RECALL',
    event.memory_recalls.map(m => `${m.kind} #${m.id}: ${m.content || m.statement}`).join('\n'));
  if (event.history_recalls?.length) addStage(stages, 'memory', 'HISTORICAL RECALL',
    event.history_recalls.map(e => `#${e.id} · ${time(e.at)}: ${e.observation?.visible_text || e.observation?.summary || ''}\nOutcome: ${e.outcome?.summary || 'No attributed action outcome'}`).join('\n\n'));
  if (event.kind === 'turn' && !event.memory_writes?.length) addStage(stages, 'memory', 'MEMORY WRITE', 'No persistent memory written in this step.');
  if (event.error) addStage(stages, 'error', 'ERROR', event.error.message || json(event.error), event.error.stage);
  const latencies = [event.inference_latency_seconds != null ? `Model ${event.inference_latency_seconds.toFixed(2)} s` : null,
    event.action_latency_seconds != null ? `Action/result ${event.action_latency_seconds.toFixed(2)} s` : null].filter(Boolean);
  if (latencies.length) addStage(stages, 'result', 'LATENCY', latencies.join(' · '));
  body.append(stages); card.append(body); debugDetails(card, event);
  return card;
}
function otherCard(event) {
  const card = el('article', 'event-card');
  const head = el('div', 'step-head');
  head.append(el('strong', '', `${event.kind.toUpperCase().replace('_', ' ')} · STEP ${fmt(event.step_number)}`),
    el('small', '', time(event.at)));
  card.append(head);
  if (event.kind === 'reflection') {
    addStage(card, 'memory', 'REFLECTION', event.episode || 'No episode summary');
    const activity = event.memory_writes || [];
    addStage(card, 'memory', 'MEMORY ACTIVITY', activity.length ? activity.map(a =>
      `${a.operation.toUpperCase()} ${a.kind}${a.id ? ` #${a.id}` : ''}: ${a.statement || a.reason || ''}`).join('\n') : 'No persistent memory written.');
  } else if (event.kind === 'freshness_failsafe') addStage(card, 'error', 'PAUSED',
    `Paused after ${event.retries} discarded decisions. No input was sent.`);
  else if (event.kind === 'error') addStage(card, 'error', 'ERROR', event.message, event.stage);
  else if (event.kind === 'memory_recall') addStage(card, 'memory', 'MEMORY RECALL',
    (event.memories || []).map(m => `${m.kind} #${m.id}: ${m.content || m.statement}`).join('\n'));
  if (event.history?.length || event.kind === 'history_recall') addStage(card, 'memory', 'HISTORICAL RECALL',
    (event.history || []).map(e => `#${e.id} · ${time(e.at)}: ${e.observation?.visible_text || e.observation?.summary || ''}`).join('\n\n') || 'No matching historical turn found.',
    event.query ? `Search: ${event.query}` : null);
  debugDetails(card, event);
  return card;
}
function stepStatus(event) {
  if (event.kind === 'stale_decision') return 'Discarded: the screen changed before input. No input was sent.';
  if (event.kind === 'decision_cancelled') return `Cancelled: ${event.reason || 'input was not sent'}.`;
  if (event.error) return `Interrupted: ${event.error.message}`;
  if (event.session_ended) return event.executed_action ? 'Session ended before the outcome was recorded.' : 'Session ended. No input was sent.';
  if (event.executed_action) return 'Input sent. Observing the outcome…';
  if (event.proposed_action || event.validated_action) return 'Checking the current screen before input…';
  return 'Observing the screen…';
}
function sessionStep(event) {
  return `${event.session_id || 'legacy'}:${event.step_number}`;
}
function collectSteps(source) {
  const steps = new Map();
  const ended = new Map(source.filter(e => e.kind === 'status' && ['STOPPED', 'ERROR'].includes(e.status)).map(e => [e.session_id, e.id]));
  for (const event of source) {
    if (!['observation', 'decision', 'action_executed', 'stale_decision', 'decision_cancelled', 'turn'].includes(event.kind) || event.step_number == null) continue;
    const key = sessionStep(event);
    const previous = steps.get(key) || {};
    if (previous.kind === 'turn') continue;
    const merged = {...previous, ...event};
    if (event.kind === 'action_executed') merged.executed_action = event.decision;
    if (event.kind === 'stale_decision' || event.kind === 'decision_cancelled') merged.executed_action = null;
    if (event.kind === 'turn' && !merged.executed_action && (event.outcome || event.result)) merged.executed_action = event.decision;
    steps.set(key, merged);
  }
  return [...steps.values()].map(event => ({...event, session_ended: ended.has(event.session_id) &&
    (event.id == null || ended.get(event.session_id) == null || ended.get(event.session_id) > event.id)}));
}
function render() {
  feed.replaceChildren();
  const steps = collectSteps(events);
  const completed = new Set(steps.filter(e => ['turn', 'stale_decision', 'decision_cancelled'].includes(e.kind)).map(sessionStep));
  if (mode === 'journal') {
    const entries = steps.sort((a, b) => b.id - a.id);
    if (!entries.length) feed.append(el('div', 'empty', 'No steps in this session yet.'));
    for (const event of entries) feed.append(journalCard(event));
    document.getElementById('feed-state').textContent = `${entries.length} steps loaded · refreshes every 1 s`;
  } else {
    const display = [...events.filter(e => e.kind === 'reflection' || e.kind === 'error' || e.kind === 'freshness_failsafe' ||
      (['memory_recall', 'history_recall'].includes(e.kind) && !completed.has(sessionStep(e)))), ...steps]
      .sort((a, b) => b.id - a.id);
    if (!display.length) feed.append(el('div', 'empty', 'No events in this session yet.'));
    for (const event of display) feed.append(['turn', 'decision', 'observation', 'action_executed', 'stale_decision', 'decision_cancelled'].includes(event.kind) ? stepCard(event) : otherCard(event));
    document.getElementById('feed-state').textContent = `${events.length} events loaded · refreshes every 1 s`;
  }
  olderButton.disabled = events.length === 0 || loading;
}
function setMode(next) {
  mode = next;
  try { localStorage.setItem('angie-view', mode); } catch (_) { /* Optional preference. */ }
  document.getElementById('journal-mode').setAttribute('aria-pressed', String(mode === 'journal'));
  document.getElementById('detailed-mode').setAttribute('aria-pressed', String(mode === 'detailed'));
  document.getElementById('view-eyebrow').textContent = mode === 'journal' ? 'JOURNAL' : 'EVENT STREAM';
  document.getElementById('view-title').textContent = mode === 'journal' ? "Angie's journey" : 'Agent steps';
  document.getElementById('stages-panel').hidden = mode === 'journal';
  render();
}
function queryUrl(params = {}) {
  const query = new URLSearchParams({limit:'100'});
  if (selected !== null) query.set('session', selected);
  for (const [key,value] of Object.entries(params)) query.set(key, String(value));
  return `/api/events?${query}`;
}
async function fetchJson(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `${response.status} ${response.statusText}`);
  return data;
}
async function refreshMemoryStatus() {
  const data = await fetchJson('/api/memory/status');
  memoryState = data;
  const rows = [['Epoch', data.memory_epoch], ['Session', data.session_id?.slice(0, 8)],
    ['Learned', data.active_learned], ['Older/inactive', data.inactive_or_prior_epoch],
    ['Action patterns', data.action_evidence], ['Archived turns', data.historical_turns_available]];
  const grid = document.getElementById('memory-grid'); grid.replaceChildren();
  for (const [name, value] of rows) grid.append(el('dt', '', name), el('dd', '', fmt(value)));
  lastMemoryRefresh = Date.now();
}
function setMemoryMessage(message, isError = false) {
  memoryMessage.textContent = message;
  memoryMessage.classList.toggle('error', isError);
}
async function awaitReset(requestId) {
  const deadline = Date.now() + 180000;
  while (Date.now() < deadline) {
    await new Promise(resolve => setTimeout(resolve, 700));
    const state = await fetchJson(`/api/memory/reset-status?id=${encodeURIComponent(requestId)}`);
    if (state.status === 'failed') throw new Error(state.error || 'Reset failed');
    if (state.status === 'complete') return state.result;
  }
  throw new Error('Reset is still pending. Check memory status before requesting another reset.');
}
async function resetMemory(scope) {
  if (resetBusy) return;
  const descriptions = {session:'start a new session', learned:'forget learned memory', full:'forget learned memory and start a new session'};
  if (prompt(`Type RESET to ${descriptions[scope]}. Audit history will be retained.`) !== 'RESET') return;
  resetBusy = true;
  document.querySelectorAll('[data-reset]').forEach(button => { button.disabled = true; });
  setMemoryMessage('Pausing Angie and waiting for a safe turn boundary…');
  try {
    const response = await fetchJson('/api/memory/reset', {method:'POST',
      headers:{'Content-Type':'application/json'}, body:json({scope, confirm:'RESET'})});
    const result = response.status === 'queued' ? await awaitReset(response.id) : response.result;
    if (result.new_session_id) selected = result.new_session_id;
    events = [];
    await refreshMemoryStatus();
    await loadSessions();
    if (selected !== null) await loadEvents(true);
    const counts = result.deactivated_counts || {};
    const removed = (counts.world || 0) + (counts.self || 0) + (counts.goals || 0) + (counts.entities || 0);
    setMemoryMessage(`${scope} reset complete · epoch ${result.new_epoch} · session ${result.new_session_id?.slice(0,8) || '—'} · ${removed} learned records cleared. Audit history retained.${result.backup_path ? ' SQLite backup created.' : ''}`);
  } catch (error) { setMemoryMessage(error.message, true); }
  finally {
    resetBusy = false;
    document.querySelectorAll('[data-reset]').forEach(button => { button.disabled = false; });
  }
}
async function loadEvents(reset = false, older = false) {
  if (loading) return;
  loading = true;
  const requestedSession = selected;
  try {
    const cursor = older && events.length ? {before:events[0].id} : (!reset && events.length ? {after:events.at(-1).id} : {});
    const fresh = await fetchJson(queryUrl(cursor));
    if (requestedSession !== selected) return;
    events = reset ? fresh : [...events, ...fresh.filter(e => !events.some(old => old.id === e.id))].sort((a,b) => a.id-b.id);
    render();
  } finally {
    loading = false; olderButton.disabled = false;
    if (requestedSession !== selected && selected !== null) loadEvents(true).catch(showError);
  }
}
async function refreshStatus() {
  const data = await fetchJson('/api/status');
  runtime = data;
  const status = data.status || 'UNKNOWN';
  document.getElementById('live-label').textContent = `${status} · ${data.status_source}`;
  document.getElementById('live-dot').className = status.toLowerCase();
  document.getElementById('controls-panel').hidden = !data.controls_available;
  const rows = [
    ['Status', status], ['Step', data.step_number], ['Run', data.session_id ? data.session_id.slice(0,8) : null],
    ['Model', data.model], ['Bridge', data.bridge], ['Last capture', time(data.last_capture_at)],
    ['Last response', time(data.last_model_response_at)], ['Last action', data.last_action?.action],
    ['Model latency', data.inference_latency_seconds != null ? `${data.inference_latency_seconds.toFixed(2)} s` : null]
  ];
  const grid = document.getElementById('status-grid'); grid.replaceChildren();
  for (const [name,value] of rows) grid.append(el('dt', '', name), el('dd', '', fmt(value)));
}
function renderSessions() {
  const prior = selected;
  const query = document.getElementById('session-search').value.trim().toLowerCase();
  const matches = sessions.filter(s => !query ||
    [s.session_id, s.summary, s.started_at, time(s.started_at), s.status].join(' ').toLowerCase().includes(query));
  sessionSelect.replaceChildren();
  for (const session of matches) {
    const value = session.session_id || 'legacy';
    const option = el('option', '', `${time(session.started_at)} · ${value === 'legacy' ? 'Legacy' : value.slice(0,8)} · ${session.summary || session.status} · step ${session.last_step || 0}`);
    option.value = value; sessionSelect.append(option);
  }
  if (!matches.length) {
    selected = null;
    events = [];
    document.getElementById('session-summary').textContent = 'No matching runs.';
  } else selected = prior && matches.some(s => (s.session_id || 'legacy') === prior) ? prior :
    (matches.find(s => s.session_id === runtime.session_id)?.session_id || matches[0].session_id || 'legacy');
  sessionSelect.value = selected;
  updateSessionActions();
  return prior !== selected;
}
function updateSessionActions() {
  const session = sessions.find(s => (s.session_id || 'legacy') === selected);
  if (session) document.getElementById('session-summary').textContent =
    `${session.summary || 'No scene recorded yet.'} · ${session.status} · ${session.event_count} events · last active ${time(session.last_at)}`;
  document.getElementById('continue-run').disabled = resumeBusy || !runtime.controls_available ||
    runtime.status === 'STOPPED' || !session?.session_id || selected === runtime.session_id ||
    session.game_id !== memoryState.game_id || session.memory_epoch !== memoryState.memory_epoch;
  document.getElementById('current-run').disabled = !runtime.session_id;
}
async function loadSessions() {
  sessions = await fetchJson('/api/sessions');
  if (renderSessions()) {
    events = [];
    if (selected !== null) await loadEvents(true); else render();
  }
}
async function selectRun(value) {
  selected = value;
  events = [];
  updateSessionActions();
  await loadEvents(true);
}
sessionSelect.addEventListener('change', () => selectRun(sessionSelect.value).catch(showError));
document.getElementById('session-search').addEventListener('input', () => {
  if (renderSessions()) { events = []; if (selected) loadEvents(true).catch(showError); else render(); }
});
document.getElementById('current-run').addEventListener('click', async () => {
  document.getElementById('session-search').value = '';
  selected = runtime.session_id;
  await loadSessions();
  await selectRun(selected);
});
document.getElementById('continue-run').addEventListener('click', async () => {
  if (resumeBusy) return;
  const target = selected;
  resumeBusy = true;
  updateSessionActions();
  const message = document.getElementById('session-message');
  message.textContent = 'Pausing Angie and waiting for the current turn to finish…';
  message.classList.remove('error');
  try {
    let state = await fetchJson('/api/session/resume', {method:'POST', headers:{'Content-Type':'application/json'},
      body:json({session_id:target})});
    const deadline = Date.now() + 180000;
    while (['queued', 'running'].includes(state.status) && Date.now() < deadline) {
      await new Promise(resolve => setTimeout(resolve, 700));
      state = await fetchJson(`/api/session/resume-status?id=${encodeURIComponent(state.id)}`);
    }
    if (state.status !== 'complete') throw new Error(state.error || 'Run switch is still pending. Check status before retrying.');
    message.textContent = `Run ${target.slice(0,8)} is ready at step ${state.result.step_number}. Adjust the game, then click Resume.`;
    await refreshStatus();
    await refreshMemoryStatus();
    await loadSessions();
  } catch (error) { message.textContent = error.message; message.classList.add('error'); }
  finally { resumeBusy = false; updateSessionActions(); }
});
document.getElementById('journal-mode').addEventListener('click', () => setMode('journal'));
document.getElementById('detailed-mode').addEventListener('click', () => setMode('detailed'));
document.querySelectorAll('[data-reset]').forEach(button => button.addEventListener('click', () => resetMemory(button.dataset.reset)));
olderButton.addEventListener('click', () => loadEvents(false, true).catch(showError));
document.getElementById('close-image').addEventListener('click', () => document.getElementById('image-dialog').close());
document.querySelectorAll('[data-command]').forEach(button => button.addEventListener('click', async () => {
  try {
    await fetchJson('/api/control', {method:'POST',headers:{'Content-Type':'application/json'},body:json({command:button.dataset.command})});
    await refreshStatus();
  } catch (error) { showError(error); }
}));
function showError(error) { document.getElementById('feed-state').textContent = `Monitor error: ${error.message}`; document.body.classList.add('error'); }
async function tick() {
  try { await refreshStatus(); if (Date.now() - lastMemoryRefresh > 10000) await refreshMemoryStatus();
    await loadSessions(); if (selected !== null) await loadEvents(); document.body.classList.remove('error'); }
  catch (error) { showError(error); }
}
setMode(mode); tick(); setInterval(tick, 1000);
