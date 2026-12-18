"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const names = {fifo: "FIFO", deadline: "Deadline-aware"};
  const policies = Object.keys(names);
  const scenarioNotes = {
    baseline: "Steady arrivals establish a non-incident control.",
    burst: "A dense arrival burst overloads the same worker pool.",
    worker_loss: "The burst continues while one worker drops out and returns."
  };
  const header = $("load");
  const pageSize = 8;
  let scenarios, current, pairs, trace, onTimeSeries, selected, page, cutoff, cursor, animation, lastDraw;

  function esc(value) {
    return String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
  }
  const ms = value => Number.isFinite(value) ? `${value.toLocaleString("en-US")} ms` : "—";
  const percent = (n, d) => d ? `${(100 * n / d).toFixed(1)}%` : "—";
  const onTime = q => Number.isFinite(q.first_token_ms) && q.first_token_ms <= q.deadline_ms;
  const wasOfferedAt = (q, at) => q.arrival_ms <= at;
  const outcome = q => onTime(q) ? "On time" : Number.isFinite(q.first_token_ms) ? "Late token"
    : ({rejected:"Rejected", expired:"Expired", queued:"Queued", running:"In flight", failed:"Failed", unresolved:"Unresolved"})[q.status] || "No token";
  const title = s => String(s ?? "").replaceAll("_", " ").replace(/^./, s => s.toUpperCase());

  function validate(packageData) {
    if (packageData?.schema_version !== 1 || !Array.isArray(packageData.scenarios) || !packageData.scenarios.length) throw Error("Invalid replay schema.");
    const seen = new Set();
    for (const scenario of packageData.scenarios) {
      if (typeof scenario.id !== "string" || seen.has(scenario.id) || !Number.isSafeInteger(scenario.cutoff_ms) || scenario.cutoff_ms <= 0) throw Error("Invalid scenario.");
      seen.add(scenario.id);
      for (const key of policies) {
        const series = scenario.policies?.[key];
        if (!series?.metrics || !series?.tenants || !Array.isArray(series.requests) || !Array.isArray(series.timeline) || !Array.isArray(series.queue)) throw Error("Missing replay policy.");
        const ids = new Set();
        for (const q of series.requests) {
          if (typeof q.id !== "string" || ids.has(q.id) || !Number.isSafeInteger(q.arrival_ms) || !Number.isSafeInteger(q.deadline_ms)
              || q.arrival_ms < 0 || q.arrival_ms > scenario.cutoff_ms || q.deadline_ms < q.arrival_ms
              || (q.first_token_ms !== null && (!Number.isSafeInteger(q.first_token_ms) || q.first_token_ms < q.arrival_ms || q.first_token_ms > scenario.cutoff_ms))) throw Error("Invalid request timeline.");
          ids.add(q.id);
        }
        if (ids.size !== series.metrics.offered || series.requests.filter(onTime).length !== series.metrics.on_time) throw Error("Headline counters do not match the recorded requests.");
      }
      const a = new Map(scenario.policies.fifo.requests.map(q => [q.id,q]));
      for (const q of scenario.policies.deadline.requests) {
        const r = a.get(q.id);
        if (!r || r.tenant !== q.tenant || r.arrival_ms !== q.arrival_ms || r.deadline_ms !== q.deadline_ms) throw Error("Policies received different workloads.");
      }
      if (a.size !== scenario.policies.deadline.requests.length) throw Error("Policies received different request counts.");
    }
    return packageData.scenarios;
  }

  function startScenario(id) {
    stopPlayback();
    current = scenarios.find(s => s.id === id);
    cutoff = current.cutoff_ms;
    cursor = cutoff;
    $("clock").max = String(cutoff);
    const outage = (current.outages || []).map(o => `worker ${o.worker} offline ${ms(o.start_ms)} to ${ms(o.end_ms)}`).join("; ");
    $("seed").textContent = `SEED ${current.seed} · ${current.workers} WORKERS · QUEUE LIMIT ${current.queue_limit} · ${ms(cutoff)}`;
    $("scenario-description").textContent = [current.description || scenarioNotes[id], outage].filter(Boolean).join(" ");
    const right = new Map(current.policies.deadline.requests.map(q => [q.id,q]));
    pairs = current.policies.fifo.requests.map(q => ({fifo:q,deadline:right.get(q.id)}));
    trace = Object.fromEntries(policies.map(key => [key,new Map()]));
    onTimeSeries = Object.fromEntries(policies.map(key => [key, current.policies[key].requests.filter(onTime).map(q => q.first_token_ms).sort((a,b) => a-b)]));
    for (const key of policies) for (const e of current.policies[key].timeline) {
      if (!e.request_id) continue;
      if (!trace[key].has(e.request_id)) trace[key].set(e.request_id,[]);
      trace[key].get(e.request_id).push(e);
    }
    $("tenant-filter").value = "all";
    $("outcome-filter").value = "all";
    const firstChange = pairs.findIndex(p => outcome(p.fifo) !== outcome(p.deadline));
    page = firstChange > -1 ? Math.floor(firstChange/pageSize) : 0;
    selected = (pairs[Math.max(0,firstChange)] || {}).fifo?.id;
    showScore();
    showRequests();
    seek(cutoff);
  }

  function showScore() {
    $("cards").innerHTML = policies.map(key => {
      const m = current.policies[key].metrics;
      return `<article class="card ${key}" aria-label="${names[key]} outcome">
      <h3>${names[key]}</h3><p class="hero-num">${percent(m.on_time,m.offered)}</p>
      <div class="ratio">${esc(m.on_time)} / ${esc(m.offered)} offered on time</div>
      <dl class="kpis"><div><dt>p95 first token</dt><dd>${ms(m.p95_ttft_ms)} (n=${esc(m.with_token)})</dd></div>
      <div><dt>Rejected / expired</dt><dd>${esc(m.rejected)} / ${esc(m.expired)}</dd></div>
      <div><dt>Still queued</dt><dd>${esc(m.queued)}</dd></div>
      <div><dt>Oldest queued at cutoff</dt><dd>${ms(m.oldest_queue_age_ms)}</dd></div></dl></article>`;
    }).join("");
    $("tenants").innerHTML = `<div class="tenant-grid">${["premium","standard"].map(tenant => `<div><h3>${tenant}</h3>
      ${policies.map(key => {
        const m=current.policies[key].tenants[tenant] || {on_time:0,offered:0};
        return `<div class="tenant-line ${key}"><span>${key === "fifo" ? "FIFO" : "Deadline"}</span><span class="bar" aria-hidden="true"><span style="width:${m.offered ? 100 * (m.on_time/m.offered) : 0}%"></span></span><span>${esc(m.on_time)}/${esc(m.offered)} ${percent(m.on_time,m.offered)}</span></div>`;
      }).join("")}</div>`).join("")}</div>`;
  }

  function drawChart() {
    const graph = $("chart");
    const queue = $("chart-mode").value === "queue";
    const width = graph.clientWidth < 550 ? 360 : 680;
    const end = width - 22;
    graph.setAttribute("viewBox", `0 0 ${width} 234`);
    graph.setAttribute("aria-label", queue ? "Waiting requests across the replay" : "Cumulative on-time first tokens across the replay");
    $("chart-note").textContent = queue
      ? "Requests waiting to start or retry. Running requests are not included."
      : "Cumulative on-time first tokens. A flat line can mean nobody received an on-time token, even if workers were busy.";
    const maxValue = queue ? current.queue_limit : current.policies.fifo.metrics.offered;
    const range=Math.max(4,Math.ceil(maxValue/4)*4);
    const x=t=>48+(end-48)*t/cutoff;
    const y=n=>202-176*n/range;
    const guides=Array.from({length:5},(_,i) => `<line x1="48" x2="${end}" y1="${y(range*i/4)}" y2="${y(range*i/4)}" stroke="#2b3c46"/><text x="40" y="${y(range*i/4)+4}" text-anchor="end">${range*i/4}</text><text x="${x(cutoff*i/4)}" y="225" text-anchor="middle">${((cutoff*i/4)/1000).toFixed(1)}s</text>`).join("");
    const traces=policies.map(key=>{
      const points = queue ? current.policies[key].queue : onTimeSeries[key].map((t,i)=>({time_ms:t,depth:i+1}));
      const path = until => {
        const visible=points.filter(p=>p.time_ms<=until);
        return `M ${x(0)} ${y(0)} ${visible.map(p=>`H ${x(p.time_ms)} V ${y(p.depth)}`).join(" ")} H ${x(until)}`;
      };
      const color=key==="fifo"?"#8fe0ce":"#f1c786";
      const dash=key==="deadline"?' stroke-dasharray="6 4"':"";
      return `<path d="${path(cutoff)}" fill="none" stroke="${color}" opacity=".19" stroke-width="2" vector-effect="non-scaling-stroke"${dash}/><path d="${path(cursor)}" fill="none" stroke="${color}" stroke-width="2.5" vector-effect="non-scaling-stroke"${dash}/>`;
    }).join("");
    const outages=(current.outages || []).map(o => `<rect x="${x(o.start_ms)}" width="${x(o.end_ms)-x(o.start_ms)}" y="26" height="176" fill="#f3aca1" opacity=".12"/><text x="${x((o.end_ms+o.start_ms)/2)}" y="20" text-anchor="middle">worker ${esc(o.worker)} offline</text>`).join("");
    graph.innerHTML = `${outages}${guides}${traces}<line x1="${x(cursor)}" x2="${x(cursor)}" y1="26" y2="202" stroke="#e9f2ef" stroke-dasharray="3 5" vector-effect="non-scaling-stroke"/>`;
  }

  function matchingRequests() {
    const tenant=$("tenant-filter").value;
    const mode=$("outcome-filter").value;
    return pairs.filter(q => (tenant==="all" || q.fifo.tenant===tenant) && (
      mode==="all" || mode==="changed" && outcome(q.fifo)!==outcome(q.deadline) || mode==="missed" && !onTime(q.fifo) && !onTime(q.deadline)));
  }

  function showRequests() {
    const rows=matchingRequests();
    const pages=Math.max(1,Math.ceil(rows.length/pageSize));
    page=Math.min(page,pages-1);
    const pageRows=rows.slice(page*pageSize,(page+1)*pageSize);
    if (!pageRows.some(q=>q.fifo.id===selected)) selected=pageRows[0]?.fifo.id;
    $("requests").innerHTML=pageRows.map(p => `<tr><td><button type="button" data-request="${esc(p.fifo.id)}" aria-pressed="${p.fifo.id===selected}">${esc(p.fifo.id)}</button></td>
      ${policies.map(key=>`<td class="${onTime(p[key])?"ok":"miss"}">${esc(outcome(p[key]))}</td>`).join("")}</tr>`).join("");
    $("page").textContent=`${page+1} / ${pages}`;
    $("prev").disabled=page===0;
    $("next").disabled=page+1>=pages;
    $("request-count").textContent=`${rows.length} of ${pairs.length} matched · outcomes at cutoff`;
    showDetail();
  }

  function eventMarkup(key) {
    return (trace[key].get(selected) || []).filter(e=>e.time_ms<=cursor).map(e =>
      `<li><time>${ms(e.time_ms)}</time> · ${esc(title(e.kind))}${Number.isInteger(e.worker)?` · W${e.worker}`:""}${Number.isInteger(e.attempt)?` · #${e.attempt}`:""}${e.reason?` · ${esc(title(e.reason))}`:""}</li>`).join("") || "<li>No events yet at this clock position.</li>";
  }

  function showDetail() {
    const q=pairs.find(p=>p.fifo.id===selected);
    if (!q) {
      $("request-detail").innerHTML="<p>No requests match these filters. Change a filter to continue.</p>";
      return;
    }
    $("request-detail").innerHTML=`<header class="detail-head"><div class="eyebrow">REQUEST TRACE</div><h3>${esc(selected)} <span class="muted">/ ${esc(q.fifo.tenant)}</span></h3><div class="muted mono">Arrived ${ms(q.fifo.arrival_ms)} · Deadline ${ms(q.fifo.deadline_ms)}</div></header>
      <div class="detail-cols">${policies.map(key=>{
        const r=q[key];
        const ttft=Number.isFinite(r.first_token_ms)?r.first_token_ms-r.arrival_ms:null;
        return `<section aria-label="${names[key]} request detail"><h4 class="${key}">${names[key]}</h4><dl>
        <dt>Delivery at cutoff</dt><dd>${esc(outcome(r))}</dd><dt>Lifecycle state</dt><dd>${esc(title(r.status))}</dd><dt>Attempts</dt><dd>${esc(r.attempts)}</dd><dt>First-token time</dt><dd>${ms(r.first_token_ms)}</dd><dt>TTFT</dt><dd>${ms(ttft)}</dd></dl>
        <div class="eyebrow">${names[key]} EVENTS TO CLOCK</div><ol class="trace" id="trace-${key}">${eventMarkup(key)}</ol></section>`;
      }).join("")}</div>`;
  }

  function seek(value) {
    cursor=Math.min(cutoff,Math.max(0,Number(value)));
    $("clock").value=String(cursor);
    $("clock").setAttribute("aria-valuetext",ms(cursor));
    $("time").value=ms(cursor);
    const offered=pairs.filter(p=>wasOfferedAt(p.fifo,cursor)).length;
    const delivered=key=>onTimeSeries[key].filter(t=>t<=cursor).length;
    $("clock-stats").textContent=`By this clock: ${offered} offered · FIFO ${delivered("fifo")} on time · Deadline ${delivered("deadline")} on time`;
    drawChart();
    if (selected) for (const key of policies) {
      const list=$(`trace-${key}`);
      if (list) list.innerHTML=eventMarkup(key);
    }
  }

  function stopPlayback() {
    if (animation !== null && animation !== undefined) cancelAnimationFrame(animation);
    animation=null;
    $("play").textContent="▶ Play replay";
  }

  function play() {
    if (animation!==null) return stopPlayback();
    const base=cursor>=cutoff?0:cursor;
    const start=performance.now();
    lastDraw=-100;
    if (base===0) seek(0);
    $("play").textContent="Ⅱ Pause replay";
    function frame(now) {
      const at=Math.floor(base+(now-start)*0.65);
      if (at>=cutoff) {
        seek(cutoff);
        stopPlayback();
        return;
      }
      if (now-lastDraw>=50) {
        seek(at);
        lastDraw=now;
      }
      animation=requestAnimationFrame(frame);
    }
    animation=requestAnimationFrame(frame);
  }

  async function init() {
    let data=window.INFERENCE_REPLAYS;
    if (!data) {
      const response=await fetch("./replays.json");
      if (!response.ok) throw Error(`Replay data returned ${response.status}.`);
      data=await response.json();
    }
    scenarios=validate(data);
    for (const scenario of scenarios) {
      const label=document.createElement("label");
      const toggle=document.createElement("input");
      const caption=document.createElement("span");
      toggle.name="scenario";
      toggle.type="radio";
      toggle.value=scenario.id;
      toggle.addEventListener("change",() => startScenario(toggle.value));
      caption.textContent=scenario.label;
      label.append(toggle,caption);
      $("scenario-tabs").append(label);
    }
    const first=scenarios.find(s=>s.id==="worker_loss") || scenarios[0];
    document.querySelectorAll("input[name=scenario]").forEach(e=>{e.checked=e.value===first.id;});
    $("clock").addEventListener("input",({target})=>{stopPlayback();seek(target.value);});
    $("play").addEventListener("click",play);
    $("tenant-filter").addEventListener("change",()=>{page=0;showRequests();});
    $("outcome-filter").addEventListener("change",()=>{page=0;showRequests();});
    function turnPage(event, step, fallback) {
      const button=event.currentTarget;
      const hadFocus=document.activeElement===button;
      page+=step;
      showRequests();
      if (hadFocus && button.disabled && !fallback.disabled) fallback.focus();
    }
    $("prev").addEventListener("click",event=>turnPage(event,-1,$("next")));
    $("next").addEventListener("click",event=>turnPage(event,1,$("prev")));
    $("requests").addEventListener("click",({target})=>{
      const button = target.closest("button[data-request]");
      if (button) {
        selected=button.dataset.request;
        $("requests").querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",String(b===button)));
        showDetail();
      }
    });
    startScenario(first.id);
    header.hidden=true;
    $("console").hidden=false;
    drawChart();
    $("chart-mode").addEventListener("change",drawChart);
    window.addEventListener("resize",drawChart);
  }
  init().catch(() => {
    header.classList.add("error");
    header.textContent="Couldn’t load a valid replay. Serve the web directory with python3 -m http.server --directory web, then reload.";
  });
})();
