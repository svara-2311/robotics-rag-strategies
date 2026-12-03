/* Pipeline console.
 *
 * One STAGES table drives both bands: the flow nodes on top and the toggle
 * cards under them, so a card can never drift from the stage it controls.
 * Spec lines and bullets read the live config, which means flipping a toggle
 * rewrites the description of what the pipeline will now actually do.
 */

/* The configuration the grid picks as best, not a hand-chosen one: of 360
   measured configurations, 15 tie at hit@1 0.935, 6 of those at MRR 0.962, and
   this one takes recall at 0.715. Every one of the 15 reranks and none uses the
   query prefix. If sweep.py ever says something else, this should follow it. */
const S = {
  strategy: 'semantic',
  scope: 'papers',
  prefix: false,
  mode: 'hybrid',
  pool: 30,
  k: 10,
  rerank: true,
  gen: true,
};

let META = { counts: {}, by_kind: {}, collections: {}, gemini_model: 'gemini' };

const n = (x) => `<b>${x}</b>`;

/* chunks the current strategy + scope can actually reach. The books live in
 * the same collections as the papers, separated only by kind=, so the
 * collection total is the wrong number to show once a scope is chosen. */
const reach = () => {
  const bk = META.by_kind[S.strategy] || {};
  const c = S.scope === 'all' ? (bk.paper || 0) + (bk.book || 0) : (bk.paper || 0);
  return c ? c.toLocaleString() : '...';
};
const hasBooks = (strategy) => (META.by_kind[strategy] || {}).book > 0;
/* answerable eval questions: the not_in_corpus rows are not scored here */
const evalN = () => ((META.eval || {}).single || 0) + ((META.eval || {}).multi || 0);
const svg = (p) => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor"
  stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">${p}</svg>`;

const ICON = {
  // the grid's winner: cup, handles, stem, base
  win: svg('<path d="M7 4h10v5a5 5 0 0 1-10 0z"/>'
    + '<path d="M7 6H4.6A2.4 2.4 0 0 0 7 9.4M17 6h2.4A2.4 2.4 0 0 1 17 9.4"/>'
    + '<path d="M12 14v3M8.5 20h7l-.6-3h-5.8z"/>'),
  // a document sliced into pieces
  chunk: svg('<rect x="3" y="3" width="18" height="18" rx="2.5"/><path d="M3 9.5h18M3 15h18"/>'),
  // points scattered in a vector space, joined
  embed: svg('<circle cx="6" cy="7" r="1.9"/><circle cx="18" cy="9.5" r="1.9"/><circle cx="10" cy="18" r="1.9"/><path d="M7.8 7.5 16.2 9M16.9 11.2 11.5 16.6M8.6 16.4 6.6 8.9"/>'),
  // search over the index
  retrieve: svg('<circle cx="11" cy="11" r="6.5"/><path d="m16 16 4.5 4.5"/>'),
  // re-sorting
  rerank: svg('<path d="M7 20V4M7 4 3.5 7.5M7 4l3.5 3.5M17 4v16M17 20l-3.5-3.5M17 20l3.5-3.5"/>'),
  // the written answer
  answer: svg('<path d="M20.5 14.5a3 3 0 0 1-3 3H8.5l-4.5 3.2V6a3 3 0 0 1 3-3h10.5a3 3 0 0 1 3 3z"/><path d="M8 8.5h8M8 12h5"/>'),
};

const STAGES = [
  {
    id: 'chunk', name: 'CHUNK', icon: ICON.chunk,
    spec: () => `strategy: ${n(S.strategy)} · corpus: `
      + n(S.scope === 'all' ? 'papers + books' : 'papers'),
    bullets: () => ({
      hierarchical: [
        'splits on detected section headings',
        'one topic per chunk, spans page breaks',
        `${n(reach())} chunks searchable in ${n('robo_hier')}`,
      ],
      fixed: [
        `recursive split, ${n(1000)} chars, ${n(150)} overlap`,
        'breaks on paragraph, then line, then space',
        `${n(reach())} chunks searchable in ${n('robo_fixed')}`,
      ],
      semantic: [
        'splits where sentence embeddings diverge',
        `${n('95th')} percentile distance threshold`,
        `${n(reach())} chunks searchable in ${n('robo_semantic')}`,
      ],
    }[S.strategy]),
  },
  {
    id: 'embed', name: 'EMBED', icon: ICON.embed,
    spec: () => `model: ${n('bge-small-en-v1.5')}`,
    bullets: () => [
      `${n(384)} dims, L2 normalised, runs locally`,
      'cosine and dot product rank alike',
      S.prefix ? 'query carries the BGE instruction prefix'
               : `silent truncation past ${n(512)} tokens`,
    ],
  },
  {
    id: 'retrieve', name: 'RETRIEVE', icon: ICON.retrieve,
    spec: () => `index: ${n('chroma hnsw')} · ef_search 100`,
    bullets: () => (S.mode === 'hybrid' ? [
      'squared L2 over normalised vectors',
      `${n('BM25Okapi')} scores the same chunks`,
      `fused by rank ${n('1/(60+r)')}, keeps ${n(S.pool)}`,
    ] : [
      'squared L2 over normalised vectors',
      'no lexical signal, blind to rare strings',
      `keeps top ${n(S.pool)} candidates`,
    ]),
  },
  {
    id: 'rerank', name: 'RERANK', icon: ICON.rerank,
    spec: () => (S.rerank ? `model: ${n('rerank-v5.0-pro')}` : `model: ${n('none')}`),
    live: () => S.rerank,
    /* The cost of skipping the cross encoder is read out of the grid for the
       configuration actually selected, never hardcoded: 0.935 was hierarchical
       with rerank, and quoting it against dense's 0.774 charged reranking for
       a gap that hybrid earns part of. Both sides come from the same two rows,
       so the claim moves when the toggles do and cannot drift from the data. */
    bullets: () => {
      const hit1 = (rerank) => {
        const row = findRun(keyFor({ ...currentCfg(), rerank }));
        const v = row && row.metrics ? row.metrics.hit1 : null;
        return v == null ? null : v.toFixed(3);
      };
      if (S.rerank) {
        return [
          `reads query + each of ${n(S.pool)} as one sequence`,
          `returns top ${n(S.k)} by relevance, not distance`,
          `paced ${n('6.5s')} per call, trial key limit`,
        ];
      }
      const off = hit1(false);
      const on = hit1(true);
      let line;
      if (on && off) line = `hit@1 ${n(on)} with it, ${n(off)} without`;
      else if (off) line = `hit@1 ${n(off)} here, unreordered`;
      else line = `ranked by distance alone, nothing measured yet`;
      return ['skipped, no cross encoder',
        `top ${n(S.k)} straight off vector distance`, line];
    },
  },
  {
    id: 'answer', name: 'ANSWER', icon: ICON.answer,
    spec: () => (S.gen ? `model: ${n(META.gemini_model)}` : `model: ${n('none')}`),
    live: () => S.gen,
    bullets: () => (S.gen ? [
      'temperature 0, sources only',
      'numbered by paper, page, section',
      'cites inline, refuses if not covered',
    ] : [
      'skipped, no model call',
      'chunks shown exactly as retrieved',
      'nothing paraphrased or smoothed',
    ]),
  },
];

const ROWS = {
  chunk: [
    { key: 'strategy', opts: [
      { v: 'hierarchical', label: 'hier' },
      { v: 'fixed', label: 'fixed' },
      { v: 'semantic', label: 'sem' }] },
    // 'needs' greys the option out on a strategy the books were never
    // ingested into, rather than letting it return an empty result
    { key: 'scope', label: 'corpus', opts: [
      { v: 'papers', label: 'papers' },
      { v: 'all', label: '+ books', needs: 'book' }] },
  ],
  embed: [{ key: 'prefix', opts: [
    { v: false, label: 'plain' },
    { v: true, label: 'query prefix' }] }],
  retrieve: [
    { key: 'mode', opts: [{ v: 'hybrid', label: 'hybrid' }, { v: 'dense', label: 'dense' }] },
    { key: 'pool', label: 'pool', nums: [10, 30, 60] },
  ],
  rerank: [
    { key: 'rerank', opts: [{ v: true, label: 'on' }, { v: false, label: 'off' }] },
    { key: 'k', label: 'keep', nums: [3, 6, 10] },
  ],
  answer: [{ key: 'gen', opts: [
    { v: true, label: 'generate' },
    { v: false, label: 'retrieval only' }] }],
};

const QUESTIONS = [
  'How does Diffusion Policy represent robot behavior?',
  'How does domain randomization help sim to real transfer?',
  'What makes a vision language action model different?',
  'Write out the Kalman filter update equations.',
];

/* each metric carries the rule that produces it, in one line */
const METRICS = [
  ['hit@1', 'hit1', 'right paper ranked first, averaged'],
  ['hit@3', 'hit3', 'right paper inside top 3, averaged'],
  ['hit@5', 'hit5', 'right paper inside top 5, averaged'],
  ['MRR', 'mrr', 'mean of 1/rank, rank 2 scores 0.50'],
  ['recall', 'recall', 'expected papers found / expected'],
  ['papers/q', 'papers_per_q', 'distinct papers per query, caps recall'],
  /* paper-level metrics collapse the chunk list to distinct ids, so a reorder
     inside the right paper is invisible to them. These two read the chunks the
     generator is actually handed, which is where reranking does its work. */
  ['chunk MRR', 'chunk_mrr', '1/rank of the first correct chunk'],
  ['chunk prec', 'chunk_prec', 'correct-paper chunks / k, averaged'],
];

/* The judged metrics are a different kind of number and the cards say so by
   sitting behind their own switch: these cost API calls, come from an LLM
   reading the answer, and exist for the configurations ragas_eval.py was
   pointed at rather than for all 432. */
const JUDGED_METRICS = [
  ['faithful', 'faithfulness', 'answer claims the context supports'],
  ['relevancy', 'answer_relevancy', 'the answer addresses the question'],
  ['ctx prec', 'context_precision', 'useful chunks ranked high'],
  ['ctx recall', 'context_recall', 'reference claims present in context'],
  ['correct', 'answer_correctness', 'against the reference answer'],
  ['similarity', 'semantic_similarity', 'cosine to the reference, no judge'],
  ['refusal', 'refusal', 'declines out-of-corpus questions'],
];

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) =>
  ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

/* ------------------------------------------------------------------ build */
function buildFlow() {
  const flow = $('flow');
  const toggles = $('toggles');
  flow.innerHTML = '';
  toggles.innerHTML = '';

  STAGES.forEach((st, i) => {
    if (i) {
      const w = document.createElement('div');
      w.className = 'wire';
      w.dataset.after = STAGES[i - 1].id;
      w.style.setProperty('--d', `${i * 0.26}s`);
      w.innerHTML = '<i></i>';
      flow.appendChild(w);

      const sp = document.createElement('div');   // keeps the columns aligned
      sp.className = 'tspacer';
      toggles.appendChild(sp);
    }

    const node = document.createElement('div');
    node.className = 'node';
    node.id = `node-${st.id}`;
    node.innerHTML = `
      <div class="hd">${st.icon}<span class="nm">${st.name}</span><span class="ms"></span></div>
      <div class="spec" id="spec-${st.id}"></div>
      <ul class="bul" id="bul-${st.id}"></ul>`;
    flow.appendChild(node);

    const card = document.createElement('div');
    card.className = 'tcard';
    card.id = `tray-${st.id}`;
    ROWS[st.id].forEach((row) => {
      const r = document.createElement('div');
      r.className = 'row';
      if (row.label) {
        const l = document.createElement('span');
        l.className = 'lbl';
        l.textContent = row.label;
        r.appendChild(l);
      }
      const items = row.nums ? row.nums.map((v) => ({ v, label: String(v) })) : row.opts;
      items.forEach((o) => {
        const b = document.createElement('button');
        b.className = 'tg';
        b.textContent = o.label;
        b.dataset.key = row.key;
        b.dataset.val = String(o.v);
        if (o.needs) b.dataset.needs = o.needs;
        b.onclick = () => { S[row.key] = o.v; render(); };
        r.appendChild(b);
      });
      card.appendChild(r);
    });
    toggles.appendChild(card);
  });
}

function buildQuestions() {
  $('qopts').innerHTML = '';
  QUESTIONS.forEach((text) => {
    const b = document.createElement('button');
    b.className = 'qopt';
    b.textContent = text;
    b.title = text;
    b.onclick = () => { $('q').value = text; $('q').focus(); };
    $('qopts').appendChild(b);
  });
}

/* ---------------------------------------------------------------- render */
function render() {
  // switching to a strategy with no books indexed cannot stay at scope=all,
  // or every query would come back empty
  if (S.scope === 'all' && META.by_kind[S.strategy] && !hasBooks(S.strategy)) {
    S.scope = 'papers';
  }

  STAGES.forEach((st, i) => {
    const live = st.live ? st.live() : true;
    const node = $(`node-${st.id}`);
    node.classList.toggle('off', !live);
    $(`tray-${st.id}`).classList.toggle('off', !live);   // tray follows its node
    if (!live) {
      node.classList.remove('done', 'running', 'timed');
      $(`tray-${st.id}`).classList.remove('done', 'running');
    }

    $(`spec-${st.id}`).innerHTML = st.spec();
    $(`bul-${st.id}`).innerHTML = st.bullets().map((b) => `<li>${b}</li>`).join('');

    if (i) {
      const prev = STAGES[i - 1];
      const prevLive = prev.live ? prev.live() : true;
      document.querySelector(`.wire[data-after="${prev.id}"]`)
        .classList.toggle('off', !(live && prevLive));
    }
  });

  // only the buttons bound to a config key: the view toggle shares the .tg
  // look but its state is the open view, not a field of S
  document.querySelectorAll('.tg[data-key]').forEach((b) => {
    const need = b.dataset.needs;
    let ok = !need || (META.by_kind[S.strategy] || {})[need] > 0;
    let why = `not ingested into the ${S.strategy} collection`;
    /* A strategy with no chunks was never ingested, and saying so beats a
       query that silently returns nothing. But only when there is a choice
       to be wrong about: with NOTHING ingested every strategy would be
       disabled, and the 432 measurements this page can still show are
       reached by switching strategy. Dimming all three would lock a visitor
       out of the comparison the project exists to make. */
    if (b.dataset.key === 'strategy' && anyIndexed() && !indexed(b.dataset.val)) {
      ok = false;
      why = `${b.dataset.val} is not ingested: `
          + `python ingest.py ${b.dataset.val} --reset`;
    }
    b.disabled = !ok;
    b.classList.toggle('dim', !ok);
    b.title = ok ? '' : why;
    b.classList.toggle('on', ok && b.dataset.val === String(S[b.dataset.key]));
  });

  /* Flipping a toggle changes which configuration is selected, so the metric
     cards follow it: a config already scored shows its numbers immediately,
     an unmeasured one goes blank. That is the coupling the page exists to
     show -- a control that changes the measurement, not just the output. */
  {
    /* The switch is the badge: it appears only where a judged row exists, so
       a reader never sees a judge view offered for a configuration no judge
       ever saw. Moving a knob away from the winner therefore takes the whole
       control away, and the view has to fall back or it would paint dots. */
    const winner = !!findJudged(configKey());
    $('evalkind').hidden = !winner;
    if (!winner) evalKind = 'retrieval';

    const known = paintMetrics();
    $('kRetrieval').classList.toggle('on', evalKind === 'retrieval');
    $('kJudged').classList.toggle('on', evalKind === 'judged');
    /* Nothing in the browser can measure a missing configuration, so the note
       names the command that would. For the grid the rerank half is the usual
       reason, being the only part that costs API calls; for the judged set
       almost everything is missing, because every row of it costs them. */
    let gap = '';
    // nothing ingested: the measurements still read, a query cannot run, and
    // the band is the only place a visitor will look for the reason
    if (!window.DEMO && !anyIndexed()) {
      gap = 'no local index: showing recorded measurements. '
          + 'python ingest.py semantic --reset to run queries';
    } else if (evalKind === 'judged') {
      if (!known) {               // unreachable: no judged row, no judge tab
        gap = 'nothing judged yet: python ragas_eval.py --sample 25';
      } else {
        /* the vendor prefix is routing, not identity: the reader wants the
           model that formed the opinion */
        const model = String(known.judge || '').split('/').pop();
        gap = `${known.questions} questions judged by ${model}`
          + (known.refusals ? `, ${known.refusals} refusal checks` : '');
      }
    } else if (!known) {
      const anyRerank = GRID.some((r) => r.key.includes('|rerank|'));
      if (!GRID.length) gap = 'no grid yet: run python sweep.py';
      else if (S.rerank && !anyRerank) gap = 'rerank is not in the grid: python sweep.py --rerank';
      else gap = `not in the grid at pool ${S.pool}, k ${S.k}: python sweep.py`;
    }
    $('tabnote').textContent = gap;
    renderCompare();            // refresh which row is the current one
  }
}

function paintCards(defs, m, decimals = 3) {
  const el = $('metrics');
  el.style.setProperty('--cols', defs.length);
  el.innerHTML = defs.map(([name, key, formula]) => {
    const v = m ? m[key] : null;
    const places = key === 'papers_per_q' ? 1 : decimals;
    const shown = v == null ? '·' : v.toFixed(places);
    return `<div class="metric${v == null ? ' pending' : ''}">
      <div class="top"><span class="n">${esc(name)}</span><span class="v">${shown}</span></div>
      <div class="f">${esc(formula)}</div></div>`;
  }).join('');
}

/* Both card sets read the same configuration key, because ragas_eval.py writes
   its rows under the key sweep.py already uses. One lookup, two tables. */
function paintMetrics() {
  const key = configKey();
  if (evalKind === 'judged') {
    const row = findJudged(key);
    paintCards(JUDGED_METRICS, row ? row.metrics : null);
    return row;
  }
  const row = findRun(key);
  paintCards(METRICS, row ? row.metrics : null);
  return row;
}

/* ------------------------------------------------------- eval results */
/* The eval is a pure function of the configuration: the same toggles send the
 * same 39 questions through the same retrieval and produce the same six
 * numbers, with no model judging anything. So a result is worth keeping and
 * safe to reuse, and the comparison is the real output -- a finding lives in
 * the difference between configurations, never in one of them alone.
 * The key carries the corpus size, so re-ingesting a collection retires its
 * old rows instead of silently comparing against a corpus that no longer
 * exists. */
/* The grid is the whole story: server computed, read only, replaced by a
   reload. There is nothing for the browser to remember, so nothing is kept in
   localStorage -- a stale row from an older flow would only show up as a
   configuration the grid cannot explain. */
let GRID = [];
let JUDGED = [];                 /* one row per configuration ragas_eval scored */
let evalKind = 'retrieval';      /* which card set the band is showing */
const findJudged = (key) => findRow(JUDGED, key);

/* The identity of a configuration is spelled the same here as in sweep.py's
   row_key, because that string is the only thing joining the two: the console
   builds a key from the toggles and looks it up. The corpus counts are part of
   it, so re-ingesting a collection retires its rows instead of silently
   comparing against a corpus that no longer exists. */
const currentCfg = () => ({
  strategy: S.strategy, scope: S.scope, mode: S.mode,
  pool: S.pool, k: S.k, rerank: S.rerank, prefix: S.prefix,
});

/* Has this clone actually ingested anything? The repo ships the code and
   every measurement but not the 288MB index, so 'nothing ingested' is the
   normal state of a fresh clone and several things below depend on it. */
const indexed = (strategy) => (META.counts || {})[strategy] > 0;
const anyIndexed = () => Object.keys(META.counts || {}).some((s) => indexed(s));

function corpusTag(strategy) {
  const bk = META.by_kind[strategy] || {};
  return `${bk.paper || 0}+${bk.book || 0}`;
}

function keyFor(c) {
  return [c.strategy, c.scope, c.mode, `pool${c.pool}`, `k${c.k}`,
    c.rerank ? 'rerank' : 'norerank', c.prefix ? 'prefix' : 'plain',
    corpusTag(c.strategy)].join('|');
}

const configKey = () => keyFor(currentCfg());

/* The corpus tag is a staleness guard: re-ingesting a collection changes the
   counts, which retires rows measured against a corpus that no longer
   exists. That is right whenever there IS a corpus. On a clone there is
   none, the tag is '0+0', and the guard would protect against a mismatch
   that cannot happen while hiding all 432 measurements the repo ships. So
   with nothing ingested the lookup drops the tag, and only then. */
const bare = (key) => key.split('|').slice(0, 7).join('|');

function findRow(rows, key) {
  const hit = rows.find((r) => r.key === key);
  if (hit || anyIndexed()) return hit;
  return rows.find((r) => bare(r.key) === bare(key));
}

const findRun = (key) => findRow(GRID, key);

/* higher is better for all but papers/q, which is a diagnostic: it says how
   many distinct papers the k slots were spent on, and caps recall. */
const CCOLS = [
  ['hit@1', 'hit1', true], ['hit@3', 'hit3', true], ['hit@5', 'hit5', true],
  ['MRR', 'mrr', true], ['recall', 'recall', true],
  ['papers/q', 'papers_per_q', false],
  ['chunk MRR', 'chunk_mrr', true], ['chunk prec', 'chunk_prec', true],
];

/* The configuration half of the table, read off the key rather than out of
   sweep.py's dotted label: one column per axis, so a column can be scanned
   down. The key is strategy|scope|mode|pool|k|rerank|prefix|tag. */
const KCOLS = [
  ['chunking', (p) => p[0]],
  ['corpus', (p) => (p[1] === 'all' ? 'papers + books' : 'papers')],
  ['retrieval', (p) => p[2]],
  ['rerank', (p) => (p[5] === 'rerank' ? 'on' : 'off')],
  ['keep', (p) => p[4].slice(1)],
  ['pool', (p) => p[3].slice(4)],
  ['query', (p) => (p[6] === 'prefix' ? 'prefix' : 'plain')],
];

let cmpAll = false;

/* The grid holds a few hundred rows, which is the wrong thing to put on
   screen: a comparison is only legible when one thing varies. The default
   view holds pool, k, prefix and scope at what is selected and lets strategy,
   retrieval mode and rerank vary, which is the comparison this project is
   about. 'show all' is there for when you want the raw grid. */
function sliceRows() {
  return GRID.filter((r) => {
    const p = r.key.split('|');         // strategy|scope|mode|pool|k|rr|pfx|tag
    const scopeOk = p[1] === S.scope
      || (p[0] === 'semantic' && p[1] === 'papers');   // no books in semantic
    return scopeOk && p[3] === `pool${S.pool}` && p[4] === `k${S.k}`
      && p[6] === (S.prefix ? 'prefix' : 'plain');
  });
}

function renderCompare() {
  // the table is not a permanent fixture: with nothing in it there is no tab
  $('cmpShow').disabled = !GRID.length;
  if (!GRID.length) {
    $('cmpBody').innerHTML =
      '<div class="empty">no configurations scored yet, run sweep.py</div>';
    showCompare(false);
    return;
  }

  const rows = (cmpAll ? [...GRID] : sliceRows())
    .sort((a, b) => (b.metrics.hit1 ?? -1) - (a.metrics.hit1 ?? -1));
  $('cmpAll').textContent = cmpAll ? 'show current slice' : `show all ${GRID.length}`;

  if (!rows.length) {
    $('cmpWhat').textContent = 'no measured configuration at these settings';
    $('cmpBody').innerHTML =
      '<div class="empty">nothing measured at these settings</div>';
    return;
  }

  /* A column every row agrees on carries no comparison, so it moves to the
     header as a held constant and the table keeps only what varies. Chunking
     stays whatever happens, because a row has to be named by something. */
  const parts = rows.map((r) => r.key.split('|'));
  const vals = (get) => [...new Set(parts.map(get))];
  const shown = KCOLS.filter(([, get], i) => i === 0 || vals(get).length > 1);
  const held = KCOLS.filter(([, get], i) => i > 0 && vals(get).length === 1)
    .map(([name, get]) => `${name} ${get(parts[0])}`);

  $('cmpWhat').textContent = (cmpAll
    ? `every measured configuration (${GRID.length})`
    : `${rows.length} of ${GRID.length} rows`)
    + (held.length ? ` · held: ${held.join(' · ')}` : '');

  const best = {};
  CCOLS.forEach(([, k, higher]) => {
    if (higher) best[k] = Math.max(...rows.map((r) => r.metrics[k] ?? -1));
  });
  const now = configKey();

  $('cmpBody').innerHTML = `
    <table class="ctable">
      <thead><tr>
        ${shown.map(([n]) => `<th class="kh">${n}</th>`).join('')}
        ${CCOLS.map(([n]) => `<th>${n}</th>`).join('')}<th>time</th></tr></thead>
      <tbody>${rows.map((r, i) => `
        <tr class="${r.key === now ? 'now' : ''}">
          ${shown.map(([, get]) => `<td class="k">${esc(get(parts[i]))}</td>`).join('')}
          ${CCOLS.map(([, k, higher]) => {
            const v = r.metrics[k];
            const txt = v == null ? '·'
              : (k === 'papers_per_q' ? v.toFixed(1) : v.toFixed(3));
            const win = higher && v != null && v === best[k] && rows.length > 1;
            return `<td class="${higher ? (win ? 'best' : '') : 'neutral'}">${txt}</td>`;
          }).join('')}
          <td class="neutral">${r.metrics.seconds != null ? `${r.metrics.seconds}s` : '·'}</td>
        </tr>`).join('')}
      </tbody>
    </table>
    <div class="cmphint">${evalN()} scored questions · 31 single paper, 8 multi
      paper · retrieval only, no model judges the answer. Precomputed by
      sweep.py, so selecting a configuration is a lookup rather than a
      39 question run.</div>`;
}

/* The panes stay put underneath: the table is laid over them, so opening it
   is not a navigation and nothing has to be restored on close. */
function showCompare(on) {
  $('cmpOverlay').hidden = !on;
  $('cmpShow').classList.toggle('on', on);
  $('cmpHide').classList.toggle('on', !on);
}

/* ------------------------------------------------------------------- run */
let source = null;

function resetNodes() {
  STAGES.forEach((st) => {
    const b = $(`node-${st.id}`);
    b.classList.remove('running', 'done', 'timed', 'failed');
    b.querySelector('.ms').textContent = '';
    $(`tray-${st.id}`).classList.remove('running', 'done');
  });
  document.querySelectorAll('.wire').forEach((w) => w.classList.remove('hot'));
}

const fmtMs = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${ms}ms`);

function setStage(id, state, ms, detail) {
  const node = $(`node-${id}`);
  if (!node) return;
  const tray = $(`tray-${id}`);
  node.classList.remove('running', 'done', 'failed');
  tray.classList.remove('running', 'done');
  document.querySelectorAll('.wire').forEach((w) => w.classList.remove('hot'));

  if (state === 'running') {
    node.classList.add('running');
    tray.classList.add('running');
    const idx = STAGES.findIndex((s) => s.id === id);
    if (idx > 0) {
      const w = document.querySelector(`.wire[data-after="${STAGES[idx - 1].id}"]`);
      if (w) w.classList.add('hot');
    }
  } else if (state === 'done') {
    node.classList.add('done');
    tray.classList.add('done');
    // A replayed stage has a detail but no honest duration. Showing the
    // detail without a time beats showing '0ms', which claims one.
    if (ms != null || detail) {
      node.classList.add('timed');
      node.querySelector('.ms').textContent =
        [ms != null ? fmtMs(ms) : null, detail || null].filter(Boolean).join(' · ');
    }
  } else if (state === 'failed') {
    node.classList.add('failed');
  }
}

/* ------------------------------------------------------------------ math */
/* Answers come back with LaTeX in them: '$\theta$', '$X \in SE(3)$'. Printed
 * raw it reads as noise, so KaTeX typesets it. The CDN can be unreachable
 * (offline, blocked), and leaving backslashes on screen would be worse than
 * what we started with -- so there is a Unicode fallback that always runs if
 * KaTeX is not there. Applied to the answer only: chunk bodies are extracted
 * PDF text where a stray '$' is a currency sign, not a delimiter. */
const GREEK = {
  alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', epsilon: 'ε', zeta: 'ζ',
  eta: 'η', theta: 'θ', iota: 'ι', kappa: 'κ', lambda: 'λ', mu: 'μ', nu: 'ν',
  xi: 'ξ', pi: 'π', rho: 'ρ', sigma: 'σ', tau: 'τ', phi: 'φ', chi: 'χ',
  psi: 'ψ', omega: 'ω', Gamma: 'Γ', Delta: 'Δ', Theta: 'Θ', Lambda: 'Λ',
  Sigma: 'Σ', Phi: 'Φ', Psi: 'Ψ', Omega: 'Ω',
};
const OPS = {
  in: '∈', notin: '∉', times: '×', cdot: '·', leq: '≤', geq: '≥', neq: '≠',
  approx: '≈', equiv: '≡', to: '→', rightarrow: '→', leftarrow: '←',
  infty: '∞', partial: '∂', nabla: '∇', sum: '∑', prod: '∏', int: '∫',
  subset: '⊂', subseteq: '⊆', forall: '∀', exists: '∃', pm: '±', mp: '∓',
  sqrt: '√', cup: '∪', cap: '∩', dot: '˙', hat: '^', top: '⊤', ldots: '…',
  dots: '…', quad: ' ', qquad: '  ', dagger: '†', ast: '∗', star: '⋆',
  prime: '′', circ: '∘', langle: '⟨', rangle: '⟩', propto: '∝', sim: '∼',
  perp: '⊥', angle: '∠', triangleq: '≜', doteq: '≐', ll: '≪', gg: '≫',
};
/* Unicode has sub/superscript forms for most of what shows up in a formula.
   A script run is converted only if EVERY character has a form -- otherwise
   '^{abc}' would come out half-raised, which reads worse than '^(abc)'. */
const SUP = {
  0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸',
  // no '(' or ')': script() falls back to '^(run)', and a parenthesis in the
  // table would let the single-character pass eat its own marker
  9: '⁹', '+': '⁺', '-': '⁻', '=': '⁼', n: 'ⁿ', i: 'ⁱ',
  T: 'ᵀ', a: 'ᵃ', b: 'ᵇ', c: 'ᶜ', d: 'ᵈ', e: 'ᵉ', f: 'ᶠ', g: 'ᵍ', h: 'ʰ',
  j: 'ʲ', k: 'ᵏ', l: 'ˡ', m: 'ᵐ', o: 'ᵒ', p: 'ᵖ', r: 'ʳ', s: 'ˢ', t: 'ᵗ',
  u: 'ᵘ', v: 'ᵛ', w: 'ʷ', x: 'ˣ', y: 'ʸ', z: 'ᶻ', '†': '⁺',
};
const SUB = {
  0: '₀', 1: '₁', 2: '₂', 3: '₃', 4: '₄', 5: '₅', 6: '₆', 7: '₇', 8: '₈',
  9: '₉', '+': '₊', '-': '₋', '=': '₌', a: 'ₐ', e: 'ₑ',
  h: 'ₕ', i: 'ᵢ', j: 'ⱼ', k: 'ₖ', l: 'ₗ', m: 'ₘ', n: 'ₙ', o: 'ₒ', p: 'ₚ',
  r: 'ᵣ', s: 'ₛ', t: 'ₜ', u: 'ᵤ', v: 'ᵥ', x: 'ₓ',
};

function script(run, table, mark) {
  const out = [...run].map((c) => table[c]);
  return out.every(Boolean) ? out.join('') : `${mark}(${run})`;
}

/* '$5 and then $7' is two prices, not a formula. Treat a span as math only if
 * it carries a LaTeX or relational marker, or is a short single token. */
const MATHY = /[\\^_=<>]/;

function texToUnicode(m) {
  return m
    // sizing and fencing commands carry no meaning once KaTeX is out of the
    // picture, and left as words they would read as '\left[' -> 'left['
    .replace(/\\(?:left|right|[bB]ig{1,2}g?)\b\s*/g, '')
    // \mathbb{R} -> R, \text{if} -> if
    .replace(/\\(?:mathbb|mathbf|mathrm|mathcal|text|operatorname)\s*\{([^{}]*)\}/g, '$1')
    // one level of nesting, because '\frac{\pi}{\pi_{old}}' is the normal
    // shape. The later passes still run over the result, so the greek and
    // subscript rules reach inside what this produces.
    .replace(/\\frac\s*\{((?:[^{}]|\{[^{}]*\})*)\}\s*\{((?:[^{}]|\{[^{}]*\})*)\}/g,
             '($1)/($2)')
    .replace(/\\[,;:!]|\\(?= )/g, ' ')              // \, \; \! thin spaces
    .replace(/\\([a-zA-Z]+)/g, (t, w) => GREEK[w] || OPS[w] || w)
    .replace(/\^\{([^{}]+)\}/g, (t, g) => script(g, SUP, '^'))
    .replace(/_\{([^{}]+)\}/g, (t, g) => script(g, SUB, '_'))
    .replace(/\^(\S)/g, (t, c) => SUP[c] || `^${c}`)
    .replace(/_(\S)/g, (t, c) => SUB[c] || `_${c}`)
    .replace(/[{}]/g, '')
    .replace(/\s{2,}/g, ' ')
    .trim();
}

function demath(s) {
  return s
    // \[ \] and \( \) cannot be anything but math, so no guard is needed
    .replace(/\\\[([\s\S]+?)\\\]/g, (full, m) => texToUnicode(m))
    .replace(/\\\(([\s\S]+?)\\\)/g, (full, m) => texToUnicode(m))
    .replace(/\$\$?([^$]+?)\$\$?/g, (full, m) => (
      !MATHY.test(m) && /\s/.test(m) ? full : texToUnicode(m)));
}

function unicodeMath(root) {
  const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const text = [];
  while (walk.nextNode()) text.push(walk.currentNode);
  text.forEach((t) => {
    if (/[$\\]/.test(t.nodeValue)) t.nodeValue = demath(t.nodeValue);
  });
}

function typeset(el) {
  if (window.renderMathInElement) {
    try {
      window.renderMathInElement(el, {
        delimiters: [
          { left: '$$', right: '$$', display: true },
          { left: '$', right: '$', display: false },
          { left: '\\[', right: '\\]', display: true },
          { left: '\\(', right: '\\)', display: false },
        ],
        throwOnError: false,
        errorColor: '#fca5a5',
      });
      return;
    } catch (_) { /* fall through to the Unicode pass */ }
  }
  unicodeMath(el);
}

/* The prompt asks for structure (see STRUCTURE in server.PROMPT): a lead
 * paragraph, '- ' bullets where the answer has parts, and equations last
 * under a 'Formula:' line. This walks the answer line by line rather than
 * running regexes over the whole string, because a list is a RUN of adjacent
 * lines and no single regex can see where that run ends.
 *
 * esc() runs first, so nothing below can inject markup. It escapes & < > "
 * and leaves '*' alone, which is what the inline pass needs. */
/* Models sometimes bold a whole opening sentence. Rendered, that is a green
 * heading where a sentence should be. Bold marks a term INSIDE a line, so a
 * span covering the entire block is dropped. Two spans ('**A** and **B**')
 * leave a stray '**' in the capture and are left alone. */
const unshout = (s) => s.replace(/^\*\*([\s\S]+)\*\*$/,
  (full, inner) => (inner.includes('**') ? full : inner));

const inlineMd = (s) => unshout(s)
  .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
  .replace(/\[(\d+)\]/g, '<span class="cite">[$1]</span>');

/* Models write display math across several lines. KaTeX matches a delimiter
 * pair only WITHIN one text node, so such a block has to survive as one. */
const DISPLAY = [['\\[', '\\]'], ['$$', '$$']];

function renderAnswer(text, failed) {
  const out = [];
  let list = null;       // 'ul' or 'ol' while one is open
  let para = [];         // lines collected for the current paragraph
  let formula = false;   // past the 'Formula:' marker
  let disp = null;       // { close, lines } while display math is open

  const endPara = () => {
    // single newlines inside a paragraph are the model separating ideas, so
    // they stay as breaks instead of being collapsed into running prose
    if (para.length) out.push(`<p>${inlineMd(para.join('<br>'))}</p>`);
    para = [];
  };
  const endList = () => { if (list) { out.push(`</${list}>`); list = null; } };
  const openList = (kind) => {
    if (list !== kind) { endList(); out.push(`<${kind}>`); list = kind; }
  };

  const endDisp = () => {
    // joined with newlines, never <br>: a break would split the text node
    // between the opening and closing delimiter and leave it untypeset
    out.push(`<div class="disp">${disp.lines.join('\n')}</div>`);
    disp = null;
  };

  for (const raw of esc(text).replace(/\r/g, '').split('\n')) {
    const line = raw.trim();

    if (disp) {                       // inside a block: take lines verbatim
      disp.lines.push(line);
      if (line.includes(disp.close)) endDisp();
      continue;
    }
    // an opener with no closer after it on the same line starts a block.
    // '$$' is its own closer, hence the search from past the opener.
    const open = DISPLAY.find(([o, c]) => {
      const at = line.indexOf(o);
      return at >= 0 && line.indexOf(c, at + o.length) < 0;
    });
    if (open) {
      endPara(); endList();
      disp = { close: open[1], lines: [line] };
      continue;
    }

    // a blank line ends a paragraph but NOT a list: models routinely put one
    // between bullets, and closing there would make every bullet its own list
    if (!line) { endPara(); continue; }

    // The appendix marker, once. Taken loosely because a model writes it
    // three ways: bare, with the maths trailing on the same line, or with a
    // note that there is none. Only a line that STARTS with the word counts,
    // so 'The formula for torque is...' stays prose.
    const mark = !formula && line.match(/^\*{0,2}(formula|notation)\*{0,2}\s*:\s*(.*)$/i);
    if (mark) {
      // 'Formula: (none required).' is the model reporting an empty section
      if (/^\(?\s*(none|n\/?a|not\s+(applicable|required|needed))\b/i.test(mark[2])) {
        continue;
      }
      endPara(); endList();
      formula = true;
      out.push(`<div class="formula"><span class="flab">${mark[1]}</span>`);
      if (mark[2]) para.push(mark[2]);   // maths trailing on the marker line
      continue;
    }

    const bullet = line.match(/^[-*\u2022]\s+(.+)$/);
    // two digits at most: '2015. Levine et al' is a sentence, not an item
    const numbered = line.match(/^\d{1,2}[.)]\s+(.+)$/);
    if (bullet) {
      endPara(); openList('ul'); out.push(`<li>${inlineMd(bullet[1])}</li>`);
    } else if (numbered) {
      endPara(); openList('ol'); out.push(`<li>${inlineMd(numbered[1])}</li>`);
    } else {
      endList(); para.push(line);
    }
  }
  endPara();
  endList();
  if (disp) endDisp();          // unterminated block: show it rather than eat it
  if (formula) out.push('</div>');
  return `<div class="answerbody${failed ? ' failed' : ''}">${out.join('')}</div>`;
}

function renderChunks(chunks) {
  return chunks.map((c) => `
    <div class="chunk">
      <div class="meta">
        <span class="rk">${String(c.rank).padStart(2, '0')}</span>
        <span class="ttl">${esc(c.title).slice(0, 70)}</span>
        ${c.kind === 'book' ? '<span class="kd">book</span>' : ''}
        · p.${c.page ?? '?'} · <span class="sec">${esc(c.section).slice(0, 48) || 'no section'}</span>
      </div>
      <div class="body">${esc(c.text)}</div>
    </div>`).join('');
}

function gradedHtml(d) {
  if (d.kind === 'absent') {
    return `<div class="graded"><span class="pill">not in corpus</span>
      <span>${esc(d.id)} has no answer in these papers. A good run says so
      instead of citing something close.</span></div>`;
  }
  const hit = d.rank != null;
  const recall = d.kind === 'multi_paper' && d.recall != null
    ? ` · recall <b>${d.recall.toFixed(2)}</b>` : '';
  return `<div class="graded${hit ? '' : ' miss'}">
    <span class="pill">${hit && d.rank === 1 ? 'hit@1' : hit ? `rank ${d.rank}` : 'miss'}</span>
    <span>${esc(d.id)} expects <b>${esc(d.paper)}</b>${recall}</span></div>`;
}

function run() {
  const q = $('q').value.trim();
  if (!q) { $('q').focus(); return; }
  if (source) source.close();

  resetNodes();
  showCompare(false);        // a query's output belongs in the query view
  $('run').disabled = true;
  $('run').textContent = 'RUNNING';
  $('answerPane').innerHTML = '<div class="empty">working</div>';
  $('chunkPane').innerHTML = '<div class="empty">working</div>';
  $('answerMeta').textContent = '';
  $('chunkMeta').textContent = '';

  const state = { chunks: [], graded: '' };
  const params = new URLSearchParams({
    q, strategy: S.strategy, scope: S.scope,
    prefix: S.prefix ? '1' : '0', mode: S.mode,
    pool: S.pool, k: S.k, rerank: S.rerank ? '1' : '0', gen: S.gen ? '1' : '0',
  });

  /* One set of handlers, two sources. Live they are fed by an EventSource;
     on a static host they are fed by a recorded run, which build_demo.py
     captured from this very stream. Keeping the handlers in one place is
     what makes a recording render exactly like the real thing. */
  const on = {};

  on.stage = (d) => setStage(d.id, d.state, d.ms, d.detail);

  on.chunks = (d) => {
    state.chunks = d.chunks;
    $('chunkPane').innerHTML = renderChunks(d.chunks);
    $('chunkMeta').textContent =
      `${d.chunks.length} chunks · ${d.papers} papers · ${d.chars.toLocaleString()} chars`;
    if (!S.gen) {
      $('answerPane').innerHTML = state.graded || '<div class="empty">generation off</div>';
    }
  };

  on.graded = (d) => {
    state.graded = gradedHtml(d);
    $('answerPane').innerHTML = state.graded + ($('answerPane').dataset.body || '');
    typeset($('answerPane'));
  };

  on.answer = (d) => {
    const body = renderAnswer(d.text, d.failed);
    $('answerPane').dataset.body = body;
    $('answerPane').innerHTML = state.graded + body;
    typeset($('answerPane'));
    // a replayed answer carries no generation time of its own, and '0ms'
    // would claim one. No number is the honest rendering of no measurement.
    $('answerMeta').textContent = d.model
      ? (d.ms ? `${d.model} · ${fmtMs(d.ms)}` : d.model) : 'failed';
  };

  on.error = (d) => {
    $('answerPane').innerHTML = `<div class="err">${esc((d && d.message)
      || 'connection lost')}</div>`;
    finish();
  };

  on.done = finish;

  if (window.DEMO) { replay(q, on); return; }

  source = new EventSource(`/api/run?${params}`);
  ['stage', 'chunks', 'graded', 'answer', 'error'].forEach((name) => {
    source.addEventListener(name, (e) => {
      let d = null;
      try { d = JSON.parse(e.data); } catch (_) { /* transport error */ }
      on[name](d);
    });
  });
  source.addEventListener('done', finish);
  source.onerror = () => finish();
}

/* ------------------------------------------------------ recorded demo */
/* On a static host there is no /api/run, so a query is answered from a run
 * build_demo.py recorded through the real pipeline. The events are replayed
 * into the same handlers a live stream feeds, with the stage timings the
 * recording carries, capped so the reranker's six seconds do not have to be
 * sat through twice. */
let DEMO_RUNS = {};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/* A recording exists for the three chunking strategies with the reranker on
 * or off. Any other configuration says so, rather than showing a near miss
 * as though it were this configuration's own output. */
function notRecorded(q) {
  const asked = String(q).toLowerCase();
  const here = Object.keys(DEMO_RUNS)
    .filter((key) => key.endsWith(`||${asked}`))
    .map((key) => key.split('||')[0]);
  if (!here.length) {
    return 'That question is not in the recorded set. Pick one of the '
      + `${new Set(Object.keys(DEMO_RUNS).map((k) => k.split('||')[1])).size} `
      + 'below, or clone the repo and run python server.py to ask your own.';
  }
  return 'Not recorded at this configuration. This demo holds the three '
    + 'chunking strategies with the reranker on or off, at pool 30, k 10, '
    + 'papers only. Clone the repo and run python server.py for the rest.';
}

async function replay(q, on) {
  const id = DEMO_RUNS[`${configKey()}||${String(q).toLowerCase()}`];
  if (!id) { on.error({ message: notRecorded(q) }); return; }
  let rec;
  try {
    rec = await fetch(`data/runs/${id}.json`).then((r) => r.json());
  } catch (_) {
    on.error({ message: 'could not load the recording' });
    return;
  }
  let answered = false;
  for (const ev of rec.events) {
    const isAnswer = ev.event === 'answer'
      || (ev.event === 'stage' && ev.data.id === 'answer');
    if (isAnswer && !S.gen) continue;        // the toggle still means something
    const fn = on[ev.event];
    // a finished stage waits out its own measured time, so the pipeline
    // animates at something like its real pace instead of flashing past
    const held = ev.event === 'stage' && ev.data.state === 'done'
      ? Math.min(ev.data.ms || 0, 700) : 90;
    await sleep(held);
    if (fn) fn(ev.data);
    if (ev.event === 'answer') answered = true;
  }
  // retrieval was recorded here but no answer was: say which, rather than
  // leaving the pane on 'working' forever
  if (S.gen && !answered) {
    on.stage({ id: 'answer', state: 'skipped' });
    $('answerPane').innerHTML = ($('answerPane').dataset.body = '')
      || `<div class="empty">no answer recorded at this configuration.
          the retrieved context is this configuration's own.</div>`;
    finish();
  }
}

function finish() {
  if (source) { source.close(); source = null; }
  $('run').disabled = false;
  $('run').textContent = 'RUN ▸';
  document.querySelectorAll('.wire').forEach((w) => w.classList.remove('hot'));
  document.querySelectorAll('.node.running, .tcard.running')
    .forEach((s) => s.classList.remove('running'));
}

/* ------------------------------------------------------------------ eval */
/* ------------------------------------------------------------------ init */
buildFlow();
buildQuestions();
render();
$('kRetrieval').querySelector('.trophy').innerHTML = ICON.win;
if (window.DEMO) {
  // 'recorded' reads as a video. It is not one: every toggle computes live
  // in the browser, and only the query RESULTS come from stored data.
  document.querySelector('.keys').innerHTML =
    '<span class="demopill">sample queries</span> clone to ask your own';
}
$('answerPane').innerHTML = '<div class="empty">no run yet</div>';
$('chunkPane').innerHTML = '<div class="empty">no run yet</div>';

$('run').onclick = run;
$('cmpShow').onclick = () => showCompare(true);
$('cmpHide').onclick = () => showCompare(false);
$('cmpClose').onclick = () => showCompare(false);
$('cmpAll').onclick = () => { cmpAll = !cmpAll; renderCompare(); };

const setKind = (kind) => { evalKind = kind; render(); };
$('kRetrieval').onclick = () => setKind('retrieval');
$('kJudged').onclick = () => setKind('judged');

/* the usual two ways out of an overlay, so it never feels like a trap */
$('cmpOverlay').onclick = (e) => {
  if (e.target === $('cmpOverlay')) showCompare(false);
};
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !$('cmpOverlay').hidden) showCompare(false);
});
renderCompare();
$('q').addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') run();
});

/* Load the precomputed grid, then the locally measured rows on top of it.
   Keys depend on META.by_kind, so meta has to land first. */
/* Three reads at startup and nothing after: the corpus counts, the measured
   grid, and whatever ragas_eval.py has judged. The judged set is allowed to
   be empty -- it usually is, since every row of it costs API calls -- so a
   failure there must not take the console down with it. */
/* A static host serves the three payloads as files next to the page; the
   live server serves them from /api. The page is identical either way. */
const API = window.DEMO
  ? { meta: 'data/meta.json', grid: 'data/grid.json', judged: 'data/judged.json' }
  : { meta: '/api/meta', grid: '/api/grid', judged: '/api/judged' };

fetch(API.meta).then((r) => r.json()).then((m) => {
  META = { ...META, ...m };
  return Promise.all([
    fetch(API.grid).then((r) => r.json()).catch(() => ({ rows: [] })),
    fetch(API.judged).then((r) => r.json()).catch(() => ({ rows: [] })),
    window.DEMO ? fetch('data/runs/index.json').then((r) => r.json())
      .catch(() => ({})) : Promise.resolve({}),
    window.DEMO ? fetch('data/questions.json').then((r) => r.json())
      .catch(() => []) : Promise.resolve([]),
  ]);
}).then(([g, j, runs, qs]) => {
  DEMO_RUNS = runs || {};
  if (window.DEMO && qs.length) {
    QUESTIONS.length = 0;
    qs.forEach((row) => QUESTIONS.push(row.text));
    buildQuestions();
  }
  const byKey = new Map(GRID.map((r) => [r.key, r]));
  (g.rows || []).forEach((r) => byKey.set(r.key, r));
  GRID = [...byKey.values()];
  JUDGED = j.rows || [];
  render();
}).catch(() => render());
