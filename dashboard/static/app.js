"use strict";

const byId = (id) => document.getElementById(id);
const families = {
  algorithmic: "#9be4d4", classifier: "#b9a7fc", "local-model": "#7fd4ff",
  prompt: "#ffd28b", hybrid: "#f6a8c4", "full-scene": "#ff9e7d",
  "narrative-plan": "#a6e38f", "voice-context": "#f2c6ff",
  competing: "#ffe875", refinement: "#8fc7fa"
};
const stageLabels = {"mini-dev": "Mini-dev", "full-dev": "Full dev", "held-out": "Held-out"};
const names = {champion: "Champion", mini_dev: "Best mini-dev", full_dev: "Best full dev", rounds: "Rounds",
  evaluations: "Evaluations", noops: "No-op candidates", promoted: "Promotions", pending_reviews: "Pending reviews"};
const unavailable = "—";
const format = (value, decimals = 3) => Number.isFinite(value) ? value.toFixed(decimals) : unavailable;
const integer = (value) => Number.isFinite(value) ? value.toLocaleString() : unavailable;
const percentage = (value) => Number.isFinite(value) ? (value * 100).toFixed(0) + "%" : unavailable;

let roundData = [];
let experimentData;
let researchData;
let currentQuota;
let lastOverview;
let lastOverviewAt = 0;
let chartSelection;
let source = "harness";
let logLines = [];
let stream;
let fallbackTimer;
let refreshBusy = false;
const state = new Map();

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value !== undefined && value !== null) node.textContent = value;
  if (className) node.className = className;
  return node;
}

function svg(tag, fields, value) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, item] of Object.entries(fields)) node.setAttribute(key, item);
  if (value !== undefined) node.textContent = value;
  return node;
}

async function request(path, text = false) {
  const response = await fetch(path, {cache: "no-store", signal: AbortSignal.timeout(8000)});
  if (!response.ok) throw new Error("HTTP " + response.status);
  return text ? response.text() : response.json();
}

function changed(key, data) {
  const signature = JSON.stringify(data);
  if (state.get(key) === signature) return false;
  state.set(key, signature);
  return true;
}

function meter(label, value) {
  const card = element("div", null, "kpi");
  card.append(element("span", label, "label"), element("strong", value));
  return card;
}

function elapsed(seconds) {
  if (!Number.isFinite(seconds)) return unavailable;
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor(seconds / 60) % 60;
  const rest = seconds % 60;
  return (hours ? hours + "h " : "") + minutes + "m " + rest + "s";
}

function updateQuota() {
  const remaining = currentQuota ? Math.ceil(currentQuota.eta - Date.now() / 1000) : 0;
  byId("quota").hidden = remaining <= 0;
  if (remaining <= 0) return;
  byId("countdown").textContent = elapsed(remaining);
  byId("eta").textContent = (currentQuota.estimated ? "Estimated " : "") +
    new Date(currentQuota.eta * 1000).toLocaleString(undefined, {dateStyle: "medium", timeStyle: "long"});
}

function stamp(epoch) {
  if (!Number.isFinite(epoch)) return unavailable;
  const d = new Date(epoch * 1000);
  const pad = (n) => String(n).padStart(2, "0");
  return d.getFullYear() + "-" + pad(d.getMonth() + 1) + "-" + pad(d.getDate()) + " " +
    pad(d.getHours()) + ":" + pad(d.getMinutes()) + ":" + pad(d.getSeconds());
}

function ago(epoch, nowSec) {
  if (!Number.isFinite(epoch)) return unavailable;
  const delta = Math.max(0, Math.floor(nowSec - epoch));
  return elapsed(delta) + " ago";
}

function tickLive() {
  const nowSec = Date.now() / 1000;
  byId("clock").textContent = stamp(nowSec);
  updateQuota();
  if (!lastOverview) return;
  const drift = Math.max(0, Math.floor((Date.now() - lastOverviewAt) / 1000));
  for (const node of document.querySelectorAll("[data-base-elapsed]")) {
    node.textContent = "Elapsed " + elapsed(Number(node.dataset.baseElapsed) + drift);
  }
  for (const node of document.querySelectorAll("[data-mtime]")) {
    node.textContent = ago(Number(node.dataset.mtime), nowSec);
  }
  const activeRun = lastOverview.current;
  if (Number.isFinite(activeRun?.started_elapsed)) {
    const label = activeRun.round ? "Round " + activeRun.round : "";
    byId("round-status").textContent = [
      label, activeRun.mode,
      activeRun.live ? "Running " + elapsed(activeRun.started_elapsed + drift) : "Harness " + lastOverview.services["prose-harness.service"].state
    ].filter(Boolean).join(" · ");
  }
}

function renderProcesses(procs, phase3, activity, experience, nowSec) {
  const pBox = byId("processes");
  if (!procs || !procs.length) {
    pBox.replaceChildren(element("p", "No active research processes detected.", "empty"));
  } else {
    pBox.replaceChildren(...procs.map((proc) => {
      const card = element("article", null, "proc");
      const head = element("header");
      head.append(element("strong", proc.role), element("span", "PID " + proc.pid, "pill active"));
      const timeRow = element("small");
      const elSpan = element("strong", "Elapsed " + elapsed(proc.elapsed_seconds), "elapsed");
      elSpan.dataset.baseElapsed = proc.elapsed_seconds;
      timeRow.append(elSpan, document.createTextNode(" · Started " + proc.started));
      card.append(head, element("p", proc.detail || unavailable, "proc-detail"), timeRow);
      return card;
    }));
  }

  const box = byId("loop-status");
  const loop = experience?.loop;
  box.hidden = !loop;
  if (loop) {
    const { caps, usage, counts } = loop;
    const why = { paradigm: "editor comparison", program: "CPU procedure", slots: "sentence slots",
      whole_passage: "connected rewrite", two_pass: "rewrite and repair", classifier: "classifier",
      algorithmic: "algorithm", hybrid: "hybrid ranking", temperature: "sampling and drift", calls: "second prose pass", recovery: "selective recovery",
      validator: "anchor validation", selector: "target ranking", filter: "span filtering", instruction: "craft direction",
      writer: "writer comparison", selection: "target coverage", confirmation: "independent replication", none: "preparing" };
    const state = loop.finished ? "complete" : loop.action === "pause" ? "paused" : "last checkpoint";
    const runtime = state === "last checkpoint" ? Math.max(loop.elapsed, nowSec - loop.started) : loop.elapsed;
    const change = loop.lever === "temperature" ? loop.temperature : loop.lever === "calls" ? loop.calls : null;
    box.replaceChildren(
      element("strong", (loop.offline ? "Offline simulation" : "Sealed rewriting") + " · round " + loop.round +
        " · " + state + " · " + elapsed(runtime)),
      element("p", why[loop.lever] + (change ? " " + change.join(" → ") : "") + " · " + loop.action + " · " + loop.reason.replaceAll("_", " ")),
      element("p", loop.mode.replaceAll("_", " ") + (loop.confirming ? " · confirming" : "") +
        " · remaining " + loop.remaining + " · lessons +" + loop.experience_delta + " · pending " + loop.pending),
      element("p", ["writer", "judge", "research"].map(k => k + " " + usage[k] + "/" + caps[k]).join(" · ")),
      ...(loop.dispatch ? [element("p", "Reserved or pending " + loop.dispatch.in_flight_reservations +
        " · completed " + loop.dispatch.completed_dispatches + " · refused " + loop.dispatch.refused_dispatches)] : []),
      element("p", "Fidelity rejected " + counts.fidelity + " · uncertain " + counts.fidelity_uncertain +
        " · literary " + counts.literary + " · skipped " + counts.skipped + " · other " +
        (counts.constraints + counts.diversity + counts.input_conflict + counts.unjudged))
    );
  }
  const trace = byId("policy-trace");
  const policy = experience?.policy;
  trace.hidden = !policy;
  trace.replaceChildren();
  if (policy) {
    trace.append(element("strong", "Offline simulation · " + policy.active));
    trace.append(element("p", "Per arm, up to " + policy.writer + " mock writer and " +
      policy.judge + " mock judge calls. No live adoption."));
    for (const item of policy.trace) {
      trace.append(element("p", item.reason + " → " + item.selection + " · " + item.version +
        " · target +2/5 at screening · useful base " + item.base + "/" + item.assigned +
        " vs challenger " + item.challenger + "/" + item.assigned + " → " +
        item.action + " (" + item.outcome + ") · remaining confirmation " + item.remaining));
    }
    trace.append(element("small", "Rollback version " + policy.rollback));
  }
  const p3Box = byId("phase3-status");
  if (!phase3) {
    p3Box.replaceChildren(element("p", "No Phase 3 trial found.", "empty"));
  } else {
    const head = element("header");
    const statusClass = phase3.live_exit_gate_passed ? "promoted" :
      (phase3.status === "blocked" ? "failed" : "active");
    head.append(element("strong", phase3.run || "Phase 3"), element("span", phase3.status || unavailable, "pill " + statusClass));
    const lines = [
      ["Rounds completed", integer(phase3.completed) + " / 2"],
      ["Live exit gate", phase3.live_exit_gate_passed ? "PASSED" : "pending"],
      ["Writer", (phase3.model || unavailable) + (Number.isFinite(phase3.temperature) ? " · temp " + phase3.temperature : "")],
      ["Strategy / workers", (phase3.strategy || unavailable) + " · workers=" + integer(phase3.workers)],
      ["Judge / held-out", (phase3.judge || unavailable) + " · held-out " + (phase3.held_out || unavailable)],
    ];
    if (phase3.error) lines.push(["Error", phase3.error]);
    const dl = element("dl", null, "kv");
    for (const [k, v] of lines) dl.append(element("dt", k), element("dd", v));
    const upd = element("small", "Updated " + stamp(phase3.updated) + " · ");
    const updAgo = element("span", ago(phase3.updated, nowSec));
    updAgo.dataset.mtime = phase3.updated;
    upd.append(updAgo);
    p3Box.replaceChildren(head, dl, upd);
  }

  byId("activity-run").textContent = activity?.run_id ? "· " + activity.run_id : "";
  const files = activity?.files || [];
  const aBox = byId("activity-list");
  if (!files.length) {
    aBox.replaceChildren(element("p", "No recent files recorded for this run.", "empty"));
  } else {
    const table = element("table", null, "activity-table");
    const headRow = table.createTHead().insertRow();
    headRow.append(element("th", "Timestamp"), element("th", "Age"), element("th", "File"));
    const body = table.createTBody();
    for (const item of files) {
      const tr = body.insertRow();
      tr.append(element("td", stamp(item.mtime), "mono"));
      const ageCell = element("td", ago(item.mtime, nowSec), "mono muted");
      ageCell.dataset.mtime = item.mtime;
      tr.append(ageCell, element("td", item.path, "mono left"));
    }
    aBox.replaceChildren(table);
  }

  const expMeta = experience?.records
    ? experience.records + " records" + (experience.updated ? " · updated " + stamp(experience.updated) : "")
    : "No records";
  byId("experience-meta").textContent = expMeta;
  byId("activity-meta").textContent = "Snapshot " + stamp(nowSec) + " · refreshes every 3s";
}

function renderOverview(data) {
  lastOverview = data;
  lastOverviewAt = Date.now();
  const nowSec = Number.isFinite(data.now) ? data.now : Date.now() / 1000;
  const {current, services, kpis, quota, bind, processes, phase3, activity, experience} = data;
  byId("run").textContent = current.run_id || "Research status";
  byId("stage").textContent = (current.live ? "" : "Last known · ") + current.stage +
    (current.progress ? " (" + current.progress.join("/") + ")" : "");
  byId("round-status").textContent = [
    current.round ? "Round " + current.round : "",
    current.mode,
    current.live
      ? (Number.isFinite(current.started_elapsed) ? "Running " + elapsed(current.started_elapsed) : "Live")
      : "Harness " + services["prose-harness.service"].state
  ].filter(Boolean).join(" · ");
  currentQuota = quota;
  updateQuota();
  renderProcesses(processes, phase3, activity, experience, nowSec);
  byId("connection").textContent = "Connected";
  byId("connection").className = "live";
  byId("services").replaceChildren(...Object.entries(services).map(([name, service]) => {
    const card = element("article", null, "service");
    const head = element("header");
    head.append(element("strong", name), element("span", service.load === "not-found" ? "Not loaded" : service.state,
      "pill " + (service.state === "active" || service.state === "failed" ? service.state : "")));
    card.append(head);
    card.append(element("small", "PID " + integer(service.pid) +
      (service.worker_pids.length ? " · Workers " + service.worker_pids.join(", ") : "") +
      " · Up " + elapsed(service.uptime)));
    card.append(element("small", "RAM " + (Number.isFinite(service.memory_bytes) ? format(service.memory_bytes / 1048576, 1) + " MiB" : unavailable) +
      " · CPU " + (Number.isFinite(service.cpu_ns) ? format(service.cpu_ns / 1e9, 1) + " s" : unavailable) +
      " · Sleep inhibition " + (service.sleep_inhibited === null ? unavailable : service.sleep_inhibited ? "on" : "off")));
    return card;
  }));
  byId("kpis").replaceChildren(...Object.entries(names).map(([key, label]) =>
    meter(label, ["champion", "mini_dev", "full_dev"].includes(key) ? format(kpis[key]) : integer(kpis[key]))));
  byId("bind").textContent = [bind.local, bind.zerotier && bind.interface + " · " + bind.zerotier].filter(Boolean).join("  |  ");
}

function filteredRounds() {
  const scope = byId("chart-scope")?.value || "independent-x2-v4";
  if (scope === "all") return roundData.filter(round => round.rubric !== "story-independent-x2-v5");
  if (scope === "current") {
    const activeRun = lastOverview?.current?.run_id;
    return activeRun ? roundData.filter((round) => round.run_id === activeRun) : [];
  }
  return roundData.filter((round) => (round.rubric || "legacy") === scope);
}

function scorePoints(rounds) {
  const ordered = [...rounds].reverse();
  return ordered.flatMap((round, index) => round.candidates.flatMap((candidate, branchIndex) => {
    const points = [];
    const x = index + (branchIndex - (round.candidates.length - 1) / 2) * 0.14;
    const stage = candidate.stage || "mini-dev";
    if (Number.isFinite(candidate.composite)) points.push({round, candidate, score: candidate.composite, stage, x});
    if (stage !== "mini-dev" && Number.isFinite(candidate.mini_dev?.composite)) {
      points.push({round, candidate, score: candidate.mini_dev.composite, stage: "mini-dev", x: x - 0.08});
    }
    if (round.selected === candidate.branch && Number.isFinite(round.held_out.composite)) {
      points.push({round, candidate, score: round.held_out.composite, stage: "held-out", x: x + 0.08});
    }
    return points;
  }));
}

function pointShape(stage, x, y, color) {
  if (stage === "held-out") return svg("path", {d: "M" + x + " " + (y - 6) + " l6 6 -6 6 -6 -6z", fill: color, class: "point"});
  if (stage === "full-dev") return svg("rect", {x: x - 4.5, y: y - 4.5, width: 9, height: 9, rx: 1, fill: color, class: "point"});
  return svg("circle", {cx: x, cy: y, r: 4.5, fill: color, class: "point"});
}

function showGates(candidate, stage) {
  const target = byId("gates");
  if (!candidate) {
    target.replaceChildren(element("p", "Gate data will appear as evaluations finish.", "empty"));
    return;
  }
  const metrics = stage === "held-out" ? candidate.test_metrics : candidate;
  const cards = [
    ["Gate 1 · Fidelity and cost", [
      "Mean fidelity " + percentage(metrics.fidelity),
      "Max LLM calls per scene " + integer(metrics.max_llm_calls) + " / ≤3",
      "Max CPU per scene " + format(metrics.max_cpu_seconds, 2) + " s / <60 s",
      Object.entries(metrics.gates || {}).map(([key, value]) => key + " " + value).join(" · ")
    ]],
    ["Gate 2 · Stylometrics", ["Mean style " + format(metrics.style), ...Object.entries(metrics.stylometrics || {})
      .map(([key, value]) => key.replaceAll("_", " ") + " " + format(value, 2))]],
    ["Gate 3 · Blind win rate", [
      "AI draft " + percentage(metrics.comparisons?.ai_draft ?? (stage !== "held-out" ? candidate.draft_win_rate : null)),
      "Champion " + percentage(metrics.comparisons?.champion ?? (stage !== "held-out" ? candidate.champion_win_rate : null)),
      "Human gold " + percentage(metrics.comparisons?.human_gold)
    ]]
  ];
  target.replaceChildren(...cards.map(([title, lines]) => {
    const card = element("div", null, "gate");
    card.append(element("h3", title), ...lines.filter(Boolean).map((line) => element("p", line)));
    return card;
  }));
}

function describePoint(point) {
  const {candidate, round, stage, score} = point;
  const metrics = stage === "held-out" ? candidate.test_metrics : candidate;
  return [
    round.run_id + " · R" + round.round + " · " + candidate.branch,
    (stageLabels[stage] || stage) + " " + format(score),
    "LLM calls " + integer(metrics.llm_calls),
    "CPU " + format(metrics.local_cpu_seconds, 2) + " s",
    candidate.hypothesis
  ].filter(Boolean).join(" · ");
}

function selectPoint(point) {
  chartSelection = [point.round.run_id, point.round.round_id, point.candidate.branch, point.stage].join("/");
  byId("chart-detail").textContent = describePoint(point);
  showGates(point.candidate, point.stage);
}

function renderChart() {
  const target = byId("chart");
  const scope = byId("chart-scope")?.value || "independent-x2-v4";
  byId("chart-scale").textContent = scope === "story-independent-x2-v5"
    ? "Experimental story fidelity · raw literary Δ · ±0.35 tie band · unjudged scenes have no literary score"
    : scope === "independent-x2-v4"
    ? "Raw weighted Δ on the 1–7 scale · ±0.35 tie band · failed gates score −1"
    : scope === "grounded-craft-v3"
    ? "Signed delta scale · 0.00 = tie/abstention · >0 = literary improvement · <0 = failure/penalty"
    : scope === "legacy"
      ? "Legacy pre-redesign rubric (0–1 composite scale, not comparable to grounded-craft-v3)"
      : scope === "current"
        ? "Filtered to active run namespace"
        : "Historical scales only · experimental v5 is shown separately";
  if (!roundData.length) return;
  const scopedRounds = filteredRounds();
  const points = scorePoints(scopedRounds);
  byId("chart-meta").textContent = points.length + " scored outcomes · " + scopedRounds.length + " rounds";
  if (!points.length) {
    target.replaceChildren(element("p",
      scope === "current"
        ? "No finalized scores for the active run yet (round still in progress). Switch scope to see prior rounds."
        : "No scored outcomes in this scope yet.",
      "empty"));
    byId("chart-detail").textContent = "Select a point to inspect its candidate and gates.";
    byId("legend").replaceChildren();
    showGates(null, "mini-dev");
    return;
  }
  const scores = points.map((point) => point.score);
  const rawMin = Math.min(0, ...scores);
  const rawMax = Math.max(0.25, ...scores);
  const yMin = Math.floor((rawMin - 0.001) * 4) / 4;
  const yMax = Math.ceil((rawMax + 0.001) * 4) / 4;
  const span = Math.max(0.25, yMax - yMin);
  const tickStep = span > 1.5 ? 0.5 : 0.25;
  const ticks = [];
  for (let v = yMin; v <= yMax + 1e-9; v += tickStep) ticks.push(Math.round(v * 100) / 100);
  if (!ticks.includes(0) && yMin < 0 && yMax > 0) ticks.push(0);
  ticks.sort((a, b) => a - b);

  const width = Math.max(300, target.clientWidth || 320);
  const height = width < 450 ? 220 : 270;
  const chart = svg("svg", {viewBox: "0 0 " + width + " " + height, role: "group", "aria-label": "Composite scores by round"});
  const left = 46, right = width - 20, top = 26, bottom = height - 38;
  const count = Math.max(1, scopedRounds.length);
  const x = (index) => left + (index + 0.5) / count * (right - left);
  const y = (value) => bottom - ((value - yMin) / span) * (bottom - top);

  for (const value of ticks) {
    const cls = value === 0 ? "zero-line" : "grid";
    chart.append(
      svg("line", {x1: left, y1: y(value), x2: right, y2: y(value), class: cls}),
      svg("text", {x: left - 6, y: y(value) + 4, "text-anchor": "end"}, value.toFixed(2))
    );
  }

  const ordered = [...scopedRounds].reverse();
  const runGroups = [];
  ordered.forEach((round, index) => {
    if (!runGroups.length || runGroups.at(-1).run_id !== round.run_id) {
      runGroups.push({run_id: round.run_id, start: index, end: index});
    } else {
      runGroups.at(-1).end = index;
    }
  });
  for (const group of runGroups) {
    if (group.start > 0) {
      const dividerX = left + group.start / count * (right - left);
      chart.append(svg("line", {x1: dividerX, y1: top, x2: dividerX, y2: bottom, class: "run-divider"}));
    }
    const midX = (x(group.start) + x(group.end)) / 2;
    const tag = group.run_id.length > 10 ? "…" + group.run_id.slice(-6) : group.run_id;
    const labelNode = svg("text", {x: midX, y: 14, "text-anchor": "middle", class: "run-tag"}, tag);
    labelNode.append(svg("title", {}, group.run_id));
    chart.append(labelNode);
  }

  const stride = Math.max(1, Math.ceil(count / Math.max(1, Math.floor((right - left) / 36))));
  ordered.forEach((round, index) => {
    if (index % stride === 0) {
      chart.append(svg("text", {x: x(index), y: bottom + 19, "text-anchor": "middle"}, "R" + round.round));
    }
  });

  for (const point of points) {
    const label = describePoint(point);
    const group = svg("g", {tabindex: 0, role: "button", "aria-label": label});
    group.append(svg("title", {}, label), svg("circle", {cx: x(point.x), cy: y(point.score), r: 10, fill: "transparent"}),
      pointShape(point.stage, x(point.x), y(point.score), families[point.candidate.family] || "#dce3ed"));
    group.addEventListener("pointerenter", () => selectPoint(point));
    group.addEventListener("focus", () => selectPoint(point));
    group.addEventListener("click", () => selectPoint(point));
    group.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        selectPoint(point);
      }
    });
    chart.append(group);
  }
  target.replaceChildren(chart);

  const presentFamilies = new Set(points.map((point) => point.candidate.family));
  const legend = [];
  for (const [name, color] of Object.entries(families)) {
    if (!presentFamilies.has(name)) continue;
    const item = element("span");
    const dot = svg("svg", {width: 13, height: 13, "aria-hidden": "true"});
    dot.append(pointShape("mini-dev", 6.5, 6.5, color));
    item.append(dot, document.createTextNode(name));
    legend.push(item);
  }
  for (const [stage, label] of Object.entries(stageLabels)) {
    const item = element("span");
    const shape = svg("svg", {width: 13, height: 13, "aria-hidden": "true"});
    shape.append(pointShape(stage, 6.5, 6.5, "#aebaca"));
    item.append(shape, document.createTextNode(label));
    legend.push(item);
  }
  byId("legend").replaceChildren(...legend);
  selectPoint(points.find((point) => [point.round.run_id, point.round.round_id, point.candidate.branch, point.stage]
    .join("/") === chartSelection) || points.at(-1));
}

function renderMatrix() {
  if (!experimentData) return;
  const {scenes, candidates, matrix} = experimentData;
  const book = byId("book");
  const selectedBook = book.value;
  const books = [...new Set(scenes.map((scene) => scene.book))].sort();
  book.replaceChildren(new Option("All books", ""), ...books.map((name) => new Option(name, name)));
  if (books.includes(selectedBook)) book.value = selectedBook;
  const shown = scenes.filter((scene) => (!byId("split").value || scene.split === byId("split").value) &&
    (!book.value || scene.book === book.value));
  const table = element("table");
  const row = table.createTHead().insertRow();
  row.append(element("th", "Scene"));
  for (const id of candidates) {
    const title = id.split("/");
    const label = title.length === 3 ? title[2] + " · " + title[1].replace("round-00000", "R") + " · " + title[0].slice(-4) : title.at(-1);
    const head = element("th", label);
    head.title = id;
    row.append(head);
  }
  const body = table.createTBody();
  for (const scene of shown) {
    const row = body.insertRow();
    const label = element("th", scene.book + " " + (scene.id.split("__").at(-1)) + " · " + scene.split);
    label.scope = "row";
    label.title = scene.id;
    row.append(label);
    for (const id of candidates) {
      const data = matrix[scene.id]?.[id];
      const cell = row.insertCell();
      if (!data) {
        cell.textContent = unavailable;
        continue;
      }
      const flag = data.decision === "noop" || data.gate === "noop" ? "NOOP" :
        data.gate === "fidelity" ? "F" : data.gate === "constraints" ? "C" : "";
      if (Number.isFinite(data.composite)) cell.className = "heat-" + Math.max(0, Math.min(4, Math.floor(data.composite * 5)));
      if (flag) cell.append(element("span", flag, "badge " + (flag === "NOOP" ? "noop" : "")));
      if (!flag || Number.isFinite(data.composite)) cell.append(document.createTextNode((flag ? " " : "") + format(data.composite)));
      cell.title = [id, scene.id, data.gate, data.decision].join(" · ");
    }
  }
  byId("matrix").replaceChildren(shown.length ? table : element("p", "No scenes match these filters.", "empty"));
}

function codeView(text, diff) {
  const box = element("div", null, "code");
  box.tabIndex = 0;
  box.setAttribute("aria-label", diff ? "Unified diff" : "Champion source code");
  let oldLine = 0, newLine = 0;
  const lines = text.split("\n");
  if (lines.at(-1) === "") lines.pop();
  lines.forEach((line, index) => {
    const header = line.match(/^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@/);
    let kind = "", label = String(index + 1);
    if (diff && header) {
      oldLine = Number(header[1]); newLine = Number(header[2]); kind = "hunk"; label = "";
    } else if (diff && line.startsWith("+") && !line.startsWith("+++")) {
      kind = "add"; label = newLine ? String(newLine++) : "";
    } else if (diff && line.startsWith("-") && !line.startsWith("---")) {
      kind = "remove"; label = oldLine ? String(oldLine++) : "";
    } else if (diff && line.startsWith(" ") && newLine) {
      oldLine++; label = String(newLine++);
    } else if (diff) label = "";
    const row = element("div", null, "code-line " + kind);
    row.append(element("span", label, "line-no"), element("span", line));
    box.append(row);
  });
  return box;
}

function renderRounds() {
  const list = byId("round-list");
  const firstRender = list.childElementCount === 0;
  const expanded = new Set([...list.querySelectorAll("details[open]")].map((node) => node.dataset.key));
  const loadedDiffs = new Map([...list.querySelectorAll(".diff-output .code")].map((code) => [code.parentElement.dataset.key, code]));
  list.replaceChildren(...roundData.map((round, index) => {
    const group = element("details");
    group.dataset.key = round.run_id + "/" + round.round_id;
    group.open = expanded.has(group.dataset.key) || (firstRender && index === 0);
    const label = element("summary", "Round " + round.round + " · " + round.run_id);
    label.append(element("small", [round.mode, round.complete ? "complete" : "partial", round.promoted ? "promoted" : ""].filter(Boolean).join(" · ")));
    group.append(label);
    if (!round.candidates.length) group.append(element("p", "Candidate results are pending.", "empty"));
    for (const candidate of round.candidates) {
      const card = element("article", null, "candidate");
      const head = element("header");
      head.append(element("h3", candidate.branch), element("span", candidate.family, "sub"),
        element("span", candidate.outcome, "pill " + (["noop", "promoted"].includes(candidate.outcome) ? candidate.outcome : "")));
      card.append(head);
      if (candidate.hypothesis) card.append(element("p", candidate.hypothesis));
      card.append(element("p", [
        (stageLabels[candidate.stage] || "Score") + " " + format(candidate.composite),
        "Passed " + integer(candidate.passed) + "/" + integer(candidate.scenes ?? candidate.evaluated),
        "Edits " + percentage(candidate.mean_edit_ratio), "Unchanged " + percentage(candidate.unchanged_rate),
        "LLM " + integer(candidate.llm_calls), "CPU " + format(candidate.local_cpu_seconds, 2) + " s"
      ].join(" · ")));
      if (round.selected === candidate.branch && Number.isFinite(round.held_out.composite)) {
        card.append(element("p", "Held-out composite " + format(round.held_out.composite)));
      }
      if (candidate.has_diff) {
        const diff = element("details");
        diff.dataset.key = group.dataset.key + "/" + candidate.branch;
        diff.open = expanded.has(diff.dataset.key);
        const output = element("div", null, "diff-output");
        output.dataset.key = diff.dataset.key;
        if (loadedDiffs.has(diff.dataset.key)) output.append(loadedDiffs.get(diff.dataset.key));
        diff.append(element("summary", "Pipeline diff"), output);
        diff.addEventListener("toggle", async () => {
          if (!diff.open || output.querySelector(".code") || output.dataset.loading) return;
          output.dataset.loading = "true";
          output.textContent = "Loading diff…";
          try {
            const path = [round.run_id, round.round_id, candidate.branch].map(encodeURIComponent).join("/");
            output.replaceChildren(codeView(await request("/api/rounds/" + path + "/diff", true), true));
          } catch {
            output.textContent = "Diff unavailable. Reopen to retry.";
          } finally {
            delete output.dataset.loading;
          }
        });
        card.append(diff);
      }
      group.append(card);
    }
    return group;
  }));
}

function inlineMarkdown(parent, content) {
  const pattern = /(`[^`]+`|\*\*[^*]+\*\*)/g;
  let index = 0;
  for (const match of content.matchAll(pattern)) {
    parent.append(document.createTextNode(content.slice(index, match.index)));
    const code = match[0].startsWith("`");
    parent.append(element(code ? "code" : "strong", match[0].slice(code ? 1 : 2, code ? -1 : -2)));
    index = match.index + match[0].length;
  }
  parent.append(document.createTextNode(content.slice(index)));
}

function markdownView(text) {
  const fragment = document.createDocumentFragment();
  let list = null, fence = null, paragraph = null;
  for (const line of text.split("\n")) {
    if (/^\s*```/.test(line)) {
      if (!fence) {
        fence = element("pre");
        fragment.append(fence);
      } else fence = null;
      list = null; paragraph = null;
      continue;
    }
    if (fence) {
      fence.append(document.createTextNode(line + "\n"));
      continue;
    }
    if (!line.trim()) {
      list = null; paragraph = null;
      continue;
    }
    const heading = line.match(/^(#{1,6})\s+(.+)$/);
    const item = line.match(/^\s*([-*]|\d+\.)\s+(.+)$/);
    if (heading) {
      const node = element(heading[1].length === 1 ? "h3" : "h4");
      inlineMarkdown(node, heading[2]);
      fragment.append(node);
      list = null; paragraph = null;
    } else if (item) {
      const tag = /\d/.test(item[1]) ? "ol" : "ul";
      if (!list || list.localName !== tag) {
        list = element(tag);
        fragment.append(list);
      }
      const entry = element("li");
      inlineMarkdown(entry, item[2]);
      list.append(entry);
      paragraph = null;
    } else if (line.startsWith(">")) {
      const quote = element("blockquote");
      inlineMarkdown(quote, line.slice(1).trimStart());
      fragment.append(quote);
      list = null; paragraph = null;
    } else {
      if (!paragraph) {
        paragraph = element("p");
        fragment.append(paragraph);
      } else paragraph.append(document.createTextNode(" "));
      inlineMarkdown(paragraph, line);
      list = null;
    }
  }
  return fragment;
}

function renderResearch(data) {
  researchData = data;
  byId("experience-md").replaceChildren(markdownView(data.experience_md || "No persistent experience recorded yet."));
  byId("experience-meta").textContent = (data.experience_records || 0) + " records" +
    (Number.isFinite(data.experience_updated) ? " · updated " + stamp(data.experience_updated) : "");
  byId("research-log").replaceChildren(markdownView(data.research_log || "No research log available."));
  byId("north-star").replaceChildren(markdownView(data.north_star || "North Star unavailable."));
  if (!byId("champion").hidden) renderChampion();
}

function renderChampion() {
  byId("champion").replaceChildren(researchData?.pipeline ? codeView(researchData.pipeline, false) :
    element("p", "Champion source unavailable.", "empty"));
}

function renderHITL(data) {
  byId("hitl-stats").replaceChildren(meter("Pending pairs", integer(data.pending_pairs)),
    meter("Pending batches (est.)", integer(data.estimated_pending_batches)),
    meter("Human votes", integer(data.votes)),
    meter("Judge agreement" + (data.comparable_votes ? " · " + data.agreements + "/" + data.comparable_votes : ""),
      data.agreement_pct === null ? unavailable : format(data.agreement_pct, 1) + "%"));
  byId("calibration").replaceChildren(markdownView(data.calibration || "No calibration notes available."));
}

function renderLogs() {
  const query = byId("log-filter").value.toLowerCase();
  const target = byId("log-window");
  const oldTop = target.scrollTop;
  const classes = [
    [/Novel prose round|Round \d+ complete/i, "log-round"],
    [/quota|retry(?:ing)?|cooldown/i, "wait"],
    [/\b(?:error|failed|failure|traceback|fidelity fail)\b/i, "error"],
    [/\b(?:passed?|promoted|success)\b/i, "pass"]
  ];
  const matching = logLines.filter((line) => line.toLowerCase().includes(query));
  target.replaceChildren(...(matching.length ? matching.map((line) =>
    element("div", line, "log-line " + (classes.find(([pattern]) => pattern.test(line))?.[1] || ""))) :
    [element("div", logLines.length ? "No matching lines." : "No complete lines available.", "empty")]));
  target.scrollTop = byId("scroll").checked ? target.scrollHeight : oldTop;
}

function startLogs() {
  stream?.close();
  clearInterval(fallbackTimer);
  const selected = source;
  const tail = Number(byId("tail").value);
  const query = "?source=" + selected + "&tail=" + tail;
  logLines = [];
  renderLogs();
  byId("log-status").textContent = "Connecting…";
  async function poll() {
    try {
      const data = await request("/api/logs" + query);
      if (selected !== source || tail !== Number(byId("tail").value)) return;
      logLines = data.lines;
      byId("log-status").textContent = "Polling every 2s";
      renderLogs();
    } catch {
      byId("log-status").textContent = "Reconnecting…";
    }
  }
  if (!window.EventSource) {
    poll();
    fallbackTimer = setInterval(poll, 2000);
    return;
  }
  const channel = new EventSource("/api/stream/logs" + query);
  stream = channel;
  channel.onmessage = (event) => {
    if (stream !== channel) return;
    const data = JSON.parse(event.data);
    clearInterval(fallbackTimer);
    fallbackTimer = undefined;
    logLines = data.lines ?? [...logLines, ...data.append].slice(-tail);
    byId("log-status").textContent = "Streaming";
    renderLogs();
  };
  channel.onerror = () => {
    if (stream !== channel || fallbackTimer) return;
    poll();
    fallbackTimer = setInterval(poll, 2000);
  };
}

async function overview() {
  if (document.hidden) return;
  try {
    renderOverview(await request("/api/overview"));
  } catch {
    byId("connection").textContent = "Connection lost";
    byId("connection").className = "";
  }
}

async function refreshDetails() {
  if (document.hidden || refreshBusy) return;
  refreshBusy = true;
  const requests = [
    ["rounds", (data) => { roundData = data.rounds; renderRounds(); renderChart(); }],
    ["experiments", (data) => { experimentData = data; renderMatrix(); }],
    ["research", renderResearch], ["hitl", renderHITL]
  ];
  try {
    await Promise.allSettled(requests.map(async ([key, render]) => {
      const data = await request("/api/" + key);
      if (changed(key, data)) render(data);
    }));
  } finally {
    refreshBusy = false;
  }
}

for (const name of ["harness", "bot"]) byId(name + "-tab").addEventListener("click", () => {
  if (source === name) return;
  source = name;
  for (const tab of ["harness", "bot"]) byId(tab + "-tab").setAttribute("aria-pressed", tab === source);
  startLogs();
});
for (const id of ["split", "book"]) byId(id).addEventListener("change", renderMatrix);
byId("chart-scope").addEventListener("change", renderChart);
byId("tail").addEventListener("change", startLogs);
byId("log-filter").addEventListener("input", renderLogs);
byId("scroll").addEventListener("change", renderLogs);
byId("jump").addEventListener("click", () => {
  const log = byId("research-log");
  log.scrollTop = log.scrollHeight;
});
byId("champion-toggle").addEventListener("click", () => {
  const panel = byId("champion");
  panel.hidden = !panel.hidden;
  byId("champion-toggle").setAttribute("aria-expanded", !panel.hidden);
  if (!panel.hidden) renderChampion();
});
window.addEventListener("resize", renderChart);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    stream?.close();
    clearInterval(fallbackTimer);
  } else {
    overview();
    refreshDetails();
    startLogs();
  }
});
overview();
refreshDetails();
startLogs();
setInterval(overview, 3000);
setInterval(refreshDetails, 10000);
setInterval(tickLive, 1000);
