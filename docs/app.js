"use strict";

(() => {
  const M = SimModel;
  const { flights, relays, points, areas } = plan;
  const $ = (s) => document.querySelector(s);
  const SVG_NS = "http://www.w3.org/2000/svg";

  function svgEl(tag, attrs = {}, text = null) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, String(v));
    }
    if (text !== null) el.textContent = text;
    return el;
  }

  // Hand-tuned static label offsets [dx, dy, anchor] for zero overlap (matching Paper Fig 7-5)
  const NODE_LABEL_OFFSETS = {
    O01: [0, 18, "middle"],
    S001: [12, 14, "start"],
    S002: [11, -7, "start"],
    S003: [0, 17, "middle"],
    S004: [12, -5, "start"],
    S005: [-11, -8, "end"],
    S006: [11, -7, "start"],
    S007: [-12, 4, "end"],
    S008: [11, -6, "start"],
    S009: [11, 13, "start"],
    S010: [0, -11, "middle"],
    S011: [11, -6, "start"],
    S012: [0, -11, "middle"],
    S013: [0, -11, "middle"],
    S014: [-4, -11, "end"],
    S015: [11, -7, "start"],
    W: [12, 5, "start"],
    E: [12, 5, "start"],
    N1: [12, -6, "start"],
  };

  const state = {
    t: 4907.0,
    selectedFlight: "T020",
    playing: false,
    speed: 60,
    showLinks: true,
    showRoutes: true,
    lightTheme: false,
    showPacks: true,
    activeFigIdx: 0,
    lastRaf: null,
  };

  // Parse URL parameters (?t=2997&flight=T010)
  const qs = new URLSearchParams(window.location.search);
  const qT = parseFloat(qs.get("t"));
  if (!Number.isNaN(qT) && qT >= 0 && qT <= M.MAX_T) {
    state.t = qT;
  }
  const qFlight = qs.get("flight");
  if (qFlight && flights[qFlight]) {
    state.selectedFlight = qFlight;
  }

  const flightKeys = Object.keys(flights);
  const choose = $("#choose");
  choose.innerHTML = flightKeys
    .map((k) => `<option value="${k}">${k} · ${flights[k].uav} (${flights[k].model})</option>`)
    .join("");

  // Populate legends
  const legendItems = [
    { key: "G01", label: "网关直连" },
    { key: "E", label: "东站中继" },
    { key: "W", label: "西站中继" },
    { key: "N1", label: "北站中继" },
    { key: "ground", label: "地面准备 / 中继往返" },
  ];

  $("#legend").innerHTML = legendItems
    .map(
      (it) =>
        `<div class="tag"><span class="dot-sw" style="background:${M.COLORS[it.key]}"></span>${it.label}</div>`
    )
    .join("");

  $("#mapLegend").innerHTML =
    `<span><i style="background:${M.COLORS.G01}"></i>直连 G01</span>` +
    `<span><i style="background:${M.COLORS.E}"></i>东站</span>` +
    `<span><i style="background:${M.COLORS.W}"></i>西站</span>` +
    `<span><i style="background:${M.COLORS.N1}"></i>北站</span>` +
    `<span><i class="tri" style="color:#edf6f9"></i>中继站 / 在途</span>`;

  // Populate Moment buttons & timeline pins
  const momentsEl = $("#moments");
  momentsEl.innerHTML = M.MOMENTS.map(
    (m) =>
      `<button type="button" class="moment-btn" data-moment="${m.id}">
        <span class="m-top">${m.badge} ${m.t.toFixed(0)} s</span>
        <span class="m-short">${m.short}</span>
      </button>`
  ).join("");

  const pinsEl = $("#pins");
  const allPins = [
    ...M.MOMENTS.map((m) => ({ t: m.t, title: `${m.badge} ${m.title} (${m.t} s)`, cls: "", flight: m.flight })),
    { t: 3600.0, title: "医疗与首批硬时限 (3600 s)", cls: "deadline", flight: null },
  ];
  pinsEl.innerHTML = allPins
    .map(
      (p) =>
        `<button type="button" class="pin ${p.cls}" style="left:${(p.t / M.MAX_T) * 100}%" title="${p.title}" data-pin-t="${p.t}" ${p.flight ? `data-pin-f="${p.flight}"` : ""}></button>`
    )
    .join("");

  // Build static Gantt Chart
  function pct(t) {
    return (t / M.GANTT_SCALE) * 100 + "%";
  }

  function buildGantt() {
    const gantt = $("#gantt");
    gantt.innerHTML = "";

    function makeRow(idHtml, cls = "") {
      const el = document.createElement("div");
      el.className = "line " + cls;
      el.innerHTML = `<div class="row-id">${idHtml}</div><div class="track"></div>`;
      gantt.append(el);
      const track = el.lastChild;
      for (let t = 0; t <= 6000; t += 1000) {
        const tick = document.createElement("div");
        tick.className = "tick";
        tick.style.left = pct(t);
        if (cls === "axis") tick.innerHTML = `<span>${t}</span>`;
        track.append(tick);
      }
      // Key moment dotted markers
      for (const m of M.MOMENTS) {
        if (cls === "axis") {
          const tag = document.createElement("span");
          tag.className = "milestone-tag";
          tag.style.left = pct(m.t);
          tag.textContent = m.badge;
          track.append(tag);
        } else {
          const line = document.createElement("div");
          line.className = "milestone-line";
          line.style.left = pct(m.t);
          track.append(line);
        }
      }
      if (cls !== "axis") {
        const dl = document.createElement("div");
        dl.className = "milestone-line deadline";
        dl.style.left = pct(3600);
        track.append(dl);
      }
      return track;
    }

    function addBar(track, start, end, parts, labelText, flightKey = null) {
      const el = document.createElement(flightKey ? "button" : "div");
      el.className = flightKey ? "flight" : "window";
      if (flightKey) {
        el.type = "button";
        el.dataset.flightKey = flightKey;
        const f = flights[flightKey];
        el.setAttribute("aria-label", `${flightKey} · ${f.route.join(" → ")}`);
      }
      el.style.left = pct(start);
      el.style.width = pct(end - start);
      const relPct = (t) => ((t - start) / (end - start)) * 100 + "%";
      for (const [a, b, site] of parts) {
        const fill = document.createElement("div");
        fill.className = "fill";
        fill.style.left = relPct(a);
        fill.style.right = ((end - b) / (end - start)) * 100 + "%";
        fill.style.background = M.COLORS[site];
        el.append(fill);
      }
      const txt = document.createElement("span");
      txt.textContent = labelText;
      const midT = (parts[0][0] + parts[parts.length - 1][1]) / 2;
      txt.style.left = relPct(midT);
      el.append(txt);
      el.title =
        `${labelText}\n` +
        parts.map(([a, b, s]) => `${M.LABELS[s]}  ${a.toFixed(1)} – ${b.toFixed(1)} s`).join("\n");
      track.append(el);
    }

    makeRow("秒", "axis");

    // Relay drones R01, R02
    const relayIds = ["R01", "R02"];
    relayIds.forEach((id, idx) => {
      const isGroupEnd = !state.showPacks && idx === relayIds.length - 1;
      const track = makeRow(`<em>${id}</em>`, isGroupEnd ? "group-end" : "");
      for (const r of relays.filter((x) => x.id === id)) {
        addBar(track, r.start, r.back, [[r.ready, r.end, r.site]], `${M.LABELS[r.site]}服务`);
      }
    });

    // Optional relay energy packs RE01-RE03
    if (state.showPacks) {
      relays.forEach((r, idx) => {
        const isLast = idx === relays.length - 1;
        const track = makeRow(`<small>${r.pack}</small>`, `pack-row ${isLast ? "group-end" : ""}`);
        const el = document.createElement("div");
        el.className = "pack-bar";
        const endVis = Math.min(M.GANTT_SCALE, r.full);
        el.style.left = pct(r.start);
        el.style.width = pct(endVis - r.start);
        const fill = document.createElement("div");
        fill.className = "fill";
        fill.style.left = "0%";
        fill.style.width = ((r.back - r.start) / (endVis - r.start)) * 100 + "%";
        fill.style.background = M.COLORS[r.site];
        fill.style.opacity = "0.78";
        el.append(fill);
        if (r.back < endVis) {
          const ch = document.createElement("div");
          ch.className = "charge";
          ch.style.left = ((r.back - r.start) / (endVis - r.start)) * 100 + "%";
          ch.style.right = "0%";
          ch.style.backgroundColor = M.COLORS[r.site] + "44";
          el.append(ch);
        }
        el.title = `${r.pack}（${M.LABELS[r.site]}）\n占用 ${r.start.toFixed(1)} – ${r.back.toFixed(1)} s\n充电至 ${r.full.toFixed(1)} s`;
        track.append(el);
      });
    }

    // Transport UAVs U01-U08
    const uavIds = [...new Set(Object.values(flights).map((f) => f.uav))].sort();
    for (const uav of uavIds) {
      const sample = Object.values(flights).find((f) => f.uav === uav);
      const track = makeRow(`${uav}<small>·${sample.model}</small>`);
      for (const [k, f] of Object.entries(flights)) {
        if (f.uav === uav) {
          addBar(track, f.start, f.back, M.commSegments(f), k, k);
        }
      }
    }
  }

  // Build Synchronized Stacked Area Telemetry Strip Chart (Paper Fig 7-8)
  function buildLoadChart() {
    const svg = $("#loadChart");
    svg.innerHTML = "";
    const W = 1000;
    const H = 108;
    const PAD_TOP = 24;
    const PAD_BOT = 12;
    const plotH = H - PAD_TOP - PAD_BOT;
    const maxY = 8; // 8 transport UAVs max
    const xOf = (t) => (t / M.GANTT_SCALE) * W;
    const yOf = (v) => PAD_TOP + plotH * (1 - v / maxY);

    // Horizontal grid lines (2, 4, 5=capacity, 8)
    for (const v of [2, 4, 6, 8]) {
      svg.append(
        svgEl("line", {
          x1: 0,
          y1: yOf(v),
          x2: W,
          y2: yOf(v),
          stroke: "#1c3645",
          "stroke-width": 1,
        })
      );
    }

    // Vertical 1000s ticks aligned with Gantt
    for (let t = 1000; t <= 6000; t += 1000) {
      svg.append(
        svgEl("line", {
          x1: xOf(t),
          y1: 0,
          x2: xOf(t),
          y2: H,
          stroke: "rgba(44,78,97,0.36)",
          "stroke-width": 1,
        })
      );
    }

    // Stacked step polygons: order bottom-to-top = W, E, N1, G01
    const order = ["W", "E", "N1", "G01"];
    const basePts = M.loadProfile;
    let prevTop = basePts.map(() => 0);

    for (const key of order) {
      const topPts = [];
      const botPts = [];
      for (let i = 0; i < basePts.length; i++) {
        const iv = basePts[i];
        const b = prevTop[i];
        const top = b + iv[key];
        topPts.push(`${xOf(iv.t0).toFixed(2)},${yOf(top).toFixed(2)}`);
        topPts.push(`${xOf(iv.t1).toFixed(2)},${yOf(top).toFixed(2)}`);
        botPts.push(`${xOf(iv.t0).toFixed(2)},${yOf(b).toFixed(2)}`);
        botPts.push(`${xOf(iv.t1).toFixed(2)},${yOf(b).toFixed(2)}`);
      }
      botPts.reverse();
      svg.append(
        svgEl("polygon", {
          points: topPts.concat(botPts).join(" "),
          fill: M.COLORS[key],
          "fill-opacity": key === "G01" ? "0.35" : "0.62",
        })
      );
      prevTop = prevTop.map((v, i) => v + basePts[i][key]);
    }

    // Capacity line c = 5
    svg.append(
      svgEl("line", {
        x1: 0,
        y1: yOf(5),
        x2: W,
        y2: yOf(5),
        stroke: "#ffb84d",
        "stroke-width": 1.2,
        "stroke-dasharray": "5 4",
        opacity: 0.78,
      })
    );

    // Key moment markers
    for (const m of M.MOMENTS) {
      svg.append(
        svgEl("line", {
          x1: xOf(m.t),
          y1: 0,
          x2: xOf(m.t),
          y2: H,
          stroke: "#3ee5c0",
          "stroke-opacity": 0.45,
          "stroke-dasharray": "2 3",
          "stroke-width": 1,
        })
      );
    }

    // Right-side numeric axis markers (c=5, max 8)
    svg.append(
      svgEl(
        "text",
        {
          x: W - 6,
          y: yOf(5) - 3,
          "text-anchor": "end",
          fill: "#ffb84d",
          "font-size": 10,
          "font-family": "Consolas,monospace",
        },
        "c = 5"
      )
    );
    svg.append(
      svgEl(
        "text",
        {
          x: W - 6,
          y: yOf(8) + 9,
          "text-anchor": "end",
          fill: "#8eaab9",
          "font-size": 10,
          "font-family": "Consolas,monospace",
        },
        "8架"
      )
    );
  }

  // Render static paper figure tabs
  function buildGallery() {
    const tabs = $("#galleryTabs");
    tabs.innerHTML = M.PAPER_FIGURES.map(
      (f, idx) =>
        `<button type="button" role="tab" data-fig-idx="${idx}" aria-selected="${idx === 0}">${f.tab}</button>`
    ).join("");
    selectFigure(0);
  }

  function selectFigure(idx) {
    state.activeFigIdx = idx;
    const f = M.PAPER_FIGURES[idx];
    $("#figure").src = f.src;
    $("#figure").alt = f.alt;
    $("#figTitle").textContent = f.title;
    $("#figCaption").textContent = f.caption;
    $("#figMeta").textContent = `${f.page} · 点击图片可全屏放大检视`;
    $("#original").href = f.src;
    document.querySelectorAll("[data-fig-idx]").forEach((btn) => {
      btn.setAttribute("aria-selected", String(Number(btn.dataset.figIdx) === idx));
    });
  }

  // Render dynamic SVG scene at time t
  function renderMap(snap) {
    const pathsG = $("#paths");
    const linksG = $("#links");
    const nodesG = $("#nodes");
    const stationsG = $("#stations");
    const planesG = $("#planes");
    pathsG.innerHTML = "";
    linksG.innerHTML = "";
    nodesG.innerHTML = "";
    stationsG.innerHTML = "";
    planesG.innerHTML = "";

    const selFlight = flights[state.selectedFlight];

    // 1. Flight routes layer
    if (state.showRoutes) {
      for (const [k, f] of Object.entries(flights)) {
        if (k === state.selectedFlight) continue;
        const pts = f.route.map((n) => M.pointXY(n).join(",")).join(" ");
        pathsG.append(
          svgEl("polyline", {
            points: pts,
            fill: "none",
            stroke: state.lightTheme ? "#476273" : "#7bb3cb",
            "stroke-opacity": state.lightTheme ? 0.25 : 0.16,
            "stroke-width": 1.3,
          })
        );
      }
    }

    // Highlight selected flight route always (subtle glow + dashed route)
    if (selFlight) {
      const selPts = selFlight.route.map((n) => M.pointXY(n).join(",")).join(" ");
      pathsG.append(
        svgEl("polyline", {
          points: selPts,
          fill: "none",
          stroke: "#3ee5c0",
          "stroke-opacity": 0.26,
          "stroke-width": 6,
          "stroke-linecap": "round",
          "stroke-linejoin": "round",
        })
      );
      pathsG.append(
        svgEl("polyline", {
          points: selPts,
          fill: "none",
          stroke: state.lightTheme ? "#0f766e" : "#74f7db",
          "stroke-width": 2.2,
          "stroke-dasharray": "6 4",
          "stroke-linecap": "round",
          "stroke-linejoin": "round",
        })
      );
    }

    // 2. Communication links layer (Backhaul + Access beams)
    const [gx, gy] = M.pointXY("O01");
    if (state.showLinks) {
      // Backhaul links from active serving stations to O01/G01
      for (const rs of snap.relays) {
        if (!rs.serving) continue;
        const [sx, sy] = M.pointXY(rs.site);
        linksG.append(
          svgEl("line", {
            x1: sx,
            y1: sy,
            x2: gx,
            y2: gy,
            stroke: M.COLORS[rs.site],
            "stroke-opacity": 0.28,
            "stroke-width": 6.5,
          })
        );
        linksG.append(
          svgEl("line", {
            x1: sx,
            y1: sy,
            x2: gx,
            y2: gy,
            stroke: M.COLORS[rs.site],
            "stroke-width": 2.3,
            class: "backhaul-line",
          })
        );
      }

      // Access links from each airborne transport UAV to its current link node
      for (const u of snap.airborne) {
        const target = u.site === "G01" ? "O01" : u.site;
        const [tx, ty] = M.pointXY(target);
        const isSel = u.key === state.selectedFlight;
        const col = M.COLORS[u.site];
        if (isSel) {
          linksG.append(
            svgEl("line", {
              x1: u.x,
              y1: u.y,
              x2: tx,
              y2: ty,
              stroke: col,
              "stroke-opacity": 0.35,
              "stroke-width": 6.5,
              class: "access-line",
            })
          );
        }
        linksG.append(
          svgEl("line", {
            x1: u.x,
            y1: u.y,
            x2: tx,
            y2: ty,
            stroke: col,
            "stroke-opacity": isSel ? 0.98 : 0.72,
            "stroke-width": isSel ? 2.5 : 1.7,
            class: "access-line",
          })
        );
      }
    }

    // Track occupied label bounding boxes (static nodes + stations) so dynamic tags never overlap
    const placedLabels = [];
    function registerLabelBox(x, y, width, height, anchor = "start") {
      const left = anchor === "end" ? x - width : anchor === "middle" ? x - width / 2 : x;
      placedLabels.push({ x0: left - 3, y0: y - height - 2, x1: left + width + 3, y1: y + 4 });
    }
    function overlapsAny(x, y, width, height, anchor = "start") {
      const left = anchor === "end" ? x - width : anchor === "middle" ? x - width / 2 : x;
      const x0 = left - 3, y0 = y - height - 2, x1 = left + width + 3, y1 = y + 4;
      if (x0 < 8 || x1 > M.SVG_W - 8 || y0 < 12 || y1 > M.SVG_H - 10) return true;
      for (const b of placedLabels) {
        if (x0 < b.x1 && x1 > b.x0 && y0 < b.y1 && y1 > b.y0) return true;
      }
      return false;
    }
    function pickLabelSlot(cx, cy, width, height) {
      const candidates = [
        [14, -10, "start"],
        [-14, -10, "end"],
        [14, 16, "start"],
        [-14, 16, "end"],
        [0, -17, "middle"],
        [0, 23, "middle"],
        [20, 4, "start"],
        [-20, 4, "end"],
        [16, -22, "start"],
        [-16, -22, "end"],
        [16, 26, "start"],
        [-16, 26, "end"],
      ];
      for (const [dx, dy, anchor] of candidates) {
        if (!overlapsAny(cx + dx, cy + dy, width, height, anchor)) {
          registerLabelBox(cx + dx, cy + dy, width, height, anchor);
          return [cx + dx, cy + dy, anchor];
        }
      }
      const [dx, dy, anchor] = candidates[0];
      registerLabelBox(cx + dx, cy + dy, width, height, anchor);
      return [cx + dx, cy + dy, anchor];
    }

    // 3. Service Areas & O01/G01 Gateway Node
    for (const [name, area] of Object.entries(areas)) {
      const [x, y] = M.pointXY(name);
      const del = snap.areaDelivered[name] || 0;
      const done = del >= area.boxes;
      const inRoute = selFlight && selFlight.route.includes(name);
      const isReceiving = snap.airborne.some((u) => u.action === "handoff" && u.from === name);

      const g = svgEl("g", { class: "node-btn" });
      if (isReceiving) {
        g.append(
          svgEl("circle", {
            cx: x,
            cy: y,
            r: 10,
            stroke: "#3ee5c0",
            class: "pulse-ring",
          })
        );
      }

      const r = inRoute ? 6.5 : 5.2;
      g.append(
        svgEl("circle", {
          cx: x,
          cy: y,
          r,
          fill: done ? "#3ee5c0" : del > 0 ? "#ffb84d" : state.lightTheme ? "#ffffff" : "#0b1e29",
          stroke: inRoute ? "#ffffff" : area.direct ? "#68b5f8" : "#9ec2d4",
          "stroke-width": inRoute ? 2.3 : 1.6,
        })
      );

      // Delivery completion tooltip & click to select related flight
      const title = `${name} · 已交付 ${del}/${area.boxes} 箱${area.direct ? "（可直连 G01）" : "（交接需中继）"}`;
      g.append(svgEl("title", {}, title));
      g.addEventListener("click", () => {
        const hit =
          snap.airborne.find((u) => flights[u.key].route.includes(name))?.key ||
          area.deliveries[0]?.[1];
        if (hit) selectFlight(hit, false);
      });

      const [dx, dy, anchor] = NODE_LABEL_OFFSETS[name] || [10, -6, "start"];
      registerLabelBox(x + dx, y + dy, name.length * 7.2, 12, anchor);
      g.append(
        svgEl(
          "text",
          {
            x: x + dx,
            y: y + dy,
            "text-anchor": anchor,
            class: "map-label",
            opacity: inRoute || done || isReceiving ? 1 : 0.82,
          },
          name
        )
      );
      nodesG.append(g);
    }

    // O01 / G01 Star Beacon
    const starPts = [];
    for (let i = 0; i < 10; i++) {
      const ang = (Math.PI / 5) * i - Math.PI / 2;
      const rad = i % 2 === 0 ? 10.5 : 4.6;
      starPts.push(`${(gx + Math.cos(ang) * rad).toFixed(1)},${(gy + Math.sin(ang) * rad).toFixed(1)}`);
    }
    const g01 = svgEl("g");
    g01.append(
      svgEl("polygon", {
        points: starPts.join(" "),
        fill: "#ef4444",
        stroke: "#ffffff",
        "stroke-width": 1.6,
        filter: "url(#glow)",
      })
    );
    const [odx, ody, oanc] = NODE_LABEL_OFFSETS.O01;
    registerLabelBox(gx + odx, gy + ody, 58, 13, oanc);
    g01.append(
      svgEl(
        "text",
        { x: gx + odx, y: gy + ody, "text-anchor": oanc, class: "map-label" },
        "O01 / G01"
      )
    );
    nodesG.append(g01);

    // 4. Relay Stations (E, W, N1) + In-transit Relay UAVs (R01, R02)
    for (const site of ["W", "E", "N1"]) {
      const [sx, sy] = M.pointXY(site);
      const active = snap.activeStations[site];
      const serving = active && active.serving;
      const linking = active && active.status === "linking";
      const col = M.COLORS[site];
      const load = snap.linkCounts[site] || 0;

      const sg = svgEl("g");
      if (serving || linking) {
        sg.append(
          svgEl("circle", {
            cx: sx,
            cy: sy,
            r: 12,
            stroke: col,
            class: "pulse-ring",
          })
        );
      }

      const tri = `${sx},${sy - 10} ${sx - 9.2},${sy + 7} ${sx + 9.2},${sy + 7}`;
      sg.append(
        svgEl("polygon", {
          points: tri,
          fill: serving ? col : state.lightTheme ? "#ffffff" : "#0a1c26",
          stroke: col,
          "stroke-width": serving ? 2 : 2.4,
          "stroke-dasharray": linking ? "3 2" : "none",
          filter: serving ? "url(#glow)" : "none",
        })
      );

      const [sdx, sdy, sanc] = NODE_LABEL_OFFSETS[site];
      const lbl = serving
        ? `${M.SHORT_SITE[site]} · ${load}架`
        : linking
        ? `${M.SHORT_SITE[site]} 建链中`
        : M.SHORT_SITE[site];
      registerLabelBox(sx + sdx, sy + sdy, lbl.length * 10, 14, sanc);
      sg.append(
        svgEl(
          "text",
          {
            x: sx + sdx,
            y: sy + sdy,
            "text-anchor": sanc,
            fill: col,
            class: "station-label",
            opacity: serving || linking ? 1 : 0.72,
          },
          lbl
        )
      );
      stationsG.append(sg);
    }

    // In-transit relay drones (outbound or returning)
    for (const rs of snap.relays) {
      if (rs.status !== "outbound" && rs.status !== "returning") continue;
      const col = M.COLORS[rs.site];
      const [sx, sy] = M.pointXY(rs.site);
      const rg = svgEl("g");
      rg.append(
        svgEl("line", {
          x1: gx,
          y1: gy,
          x2: sx,
          y2: sy,
          stroke: col,
          "stroke-opacity": 0.4,
          "stroke-dasharray": "4 4",
          "stroke-width": 1.6,
        })
      );
      const tri = `${rs.x},${rs.y - 8.5} ${rs.x - 7.8},${rs.y + 6} ${rs.x + 7.8},${rs.y + 6}`;
      rg.append(
        svgEl("polygon", {
          points: tri,
          fill: col,
          stroke: "#ffffff",
          "stroke-width": 1.8,
        })
      );
      const tagText = `${rs.id} ${rs.status === "outbound" ? "→" + M.SHORT_SITE[rs.site] : "返航"}`;
      const [rx, ry, ranc] = pickLabelSlot(rs.x, rs.y, tagText.length * 8.5, 13);
      rg.append(
        svgEl(
          "text",
          {
            x: rx.toFixed(1),
            y: ry.toFixed(1),
            "text-anchor": ranc,
            fill: state.lightTheme ? "#9a3412" : col,
            class: "plane-tag",
          },
          tagText
        )
      );
      stationsG.append(rg);
    }

    // 5. Airborne Transport UAVs (collision-free against static nodes, stations & other UAVs)
    const orderedAir = [...snap.airborne].sort((a, b) =>
      a.key === state.selectedFlight ? 1 : b.key === state.selectedFlight ? -1 : 0
    );

    for (const u of orderedAir) {
      const isSel = u.key === state.selectedFlight;
      const col = M.MODEL_COLORS[u.model];
      const linkCol = M.COLORS[u.site];
      const pg = svgEl("g", {
        class: "plane-btn",
        transform: `translate(${u.x.toFixed(1)},${u.y.toFixed(1)})`,
      });

      pg.append(
        svgEl("circle", {
          r: isSel ? 15.5 : 11,
          fill: isSel ? linkCol + "28" : "none",
          stroke: isSel ? (state.lightTheme ? "#0f766e" : "#ffffff") : linkCol,
          "stroke-width": isSel ? 2.2 : 1.3,
          "stroke-opacity": isSel ? 0.98 : 0.72,
          class: "uav-ring",
        })
      );

      const icon = svgEl("use", {
        href: "#uav-icon",
        color: col,
        transform: `rotate(${u.heading.toFixed(1)}) scale(${isSel ? 1.04 : 0.84})`,
      });
      pg.append(icon);

      pg.append(
        svgEl(
          "title",
          {},
          `${u.key} (${u.uav}·${u.model}型)\n阶段: ${u.stage}\n保障: ${M.LABELS[u.site]}`
        )
      );
      pg.addEventListener("click", (ev) => {
        ev.stopPropagation();
        selectFlight(u.key, false);
      });
      planesG.append(pg);

      const [lx, ly, lanc] = pickLabelSlot(u.x, u.y, 32, 12);
      const tagColor = isSel ? (state.lightTheme ? "#064e3b" : "#ffffff") : state.lightTheme ? "#0f172a" : col;
      planesG.append(
        svgEl(
          "text",
          {
            x: lx.toFixed(1),
            y: ly.toFixed(1),
            "text-anchor": lanc,
            fill: tagColor,
            class: "plane-tag",
          },
          u.key
        )
      );
    }
  }

  // Update telemetry bar, inspector, moments, and Gantt playhead
  function renderUI() {
    const snap = M.getSnapshot(state.t);
    renderMap(snap);

    // Clock & slider
    $("#clock").textContent = state.t.toFixed(1);
    $("#seek").value = state.t.toFixed(1);

    // Telemetry strip
    $("#air").textContent = snap.airborne.length;
    $("#direct").textContent = snap.directCount;
    $("#indirect").textContent = snap.relayCount;
    const onlineNames = Object.keys(snap.activeStations)
      .filter((k) => snap.activeStations[k].serving)
      .map((k) => M.SHORT_SITE[k]);
    $("#activeRelays").textContent = onlineNames.length ? onlineNames.join(" + ") : "待建链";
    $("#delivered").textContent = snap.delivered;
    $("#deliveryBar").style.width = `${(snap.delivered / 80) * 100}%`;

    // Gantt & load chart synchronized playhead
    const ratio = state.t / M.GANTT_SCALE;
    $("#playhead").style.left = `calc(66px + (100% - 66px) * ${ratio})`;

    // Highlight nearest moment card
    let matchedMoment = null;
    for (const m of M.MOMENTS) {
      if (Math.abs(state.t - m.t) <= 35) {
        matchedMoment = m;
        break;
      }
    }
    document.querySelectorAll("[data-moment]").forEach((btn) => {
      btn.classList.toggle("active", Boolean(matchedMoment && btn.dataset.moment === matchedMoment.id));
    });
    if (matchedMoment) {
      $("#comment").textContent = matchedMoment.summary;
    } else {
      const movingRelays = snap.relays.filter((r) => r.status === "outbound" || r.status === "returning");
      if (movingRelays.length) {
        const mr = movingRelays[0];
        $("#comment").textContent =
          `${mr.id} 正${mr.status === "outbound" ? "飞往" + M.SHORT_SITE[mr.site] : "自" + M.SHORT_SITE[mr.site] + "返航"}；` +
          `当前在空运输机 ${snap.airborne.length} 架（直连 ${snap.directCount}、中继 ${snap.relayCount}），累计交付 ${snap.delivered}/80 箱。`;
      } else if (onlineNames.length) {
        $("#comment").textContent =
          `当前在线中继：${onlineNames.join("、")}。在空运输机 ${snap.airborne.length} 架（直连 ${snap.directCount}、中继 ${snap.relayCount}），全程零中断；已按期交付 ${snap.delivered}/80 箱。`;
      } else {
        $("#comment").textContent =
          state.t < 743.6
            ? `任务初期：中继机 R01、R02 正在准备或飞赴西站、东站建链，首批运输机沿近区直连通道出动。`
            : `全部 80 箱应急物资已准时交付，运输与中继机队陆续完成返航。`;
      }
    }

    // Update Flight Inspector live stage & active segment highlight
    renderFlightLiveStage();
  }

  function renderFlightInspector() {
    const k = state.selectedFlight;
    const f = flights[k];
    choose.value = k;

    document.querySelectorAll("[data-flight-key]").forEach((el) => {
      el.classList.toggle("selected", el.dataset.flightKey === k);
    });

    $("#info").innerHTML =
      `<div class="route-head">` +
      `<span class="route-code">${f.route.join(" → ")}</span>` +
      `<span class="uav-pill">${f.uav} · ${f.model}型 · ${f.battery}</span>` +
      `</div>` +
      `<div class="mini-stats">` +
      `<div><span>载货</span><b>${f.n} 箱 / ${f.kg} kg</b></div>` +
      `<div><span>能耗</span><b>${f.energy.toFixed(2)} kWh</b></div>` +
      `<div><span>返航 SOC</span><b>${f.soc.toFixed(2)}%</b></div>` +
      `</div>`;

    // Cargo chips
    const cargoHtml = f.cargo
      .map(([area, type, cnt]) => {
        const isMed = type === "医疗物资";
        return `<span class="cargo-chip ${isMed ? "med" : ""}">${area} ${type} ×${cnt}</span>`;
      })
      .join("");
    const hardChip = f.hard
      ? `<span class="cargo-chip med">硬时限 ≤ ${f.hard.toFixed(0)} s</span>`
      : "";
    $("#cargo").innerHTML = cargoHtml + hardChip;

    // Clickable communication segments
    const segs = M.commSegments(f);
    $("#segments").innerHTML =
      `<div class="seg-title">通信保障接力（点击时段跳转）</div>` +
      segs
        .map(
          ([a, b, s], idx) =>
            `<button type="button" class="seg-row" data-seg-idx="${idx}" data-seg-t="${a}">` +
            `<span class="dot-sw" style="background:${M.COLORS[s]}"></span>` +
            `<span>${M.LABELS[s]}</span>` +
            `<time>${a.toFixed(1)} – ${b.toFixed(1)} s</time>` +
            `</button>`
        )
        .join("");

    renderFlightLiveStage();
  }

  function renderFlightLiveStage() {
    const k = state.selectedFlight;
    const f = flights[k];
    const st = M.getFlightState(k, state.t);

    let badgeDot = M.COLORS.ground;
    let label = "";
    let rightText = `${f.takeoff.toFixed(0)} – ${f.back.toFixed(0)} s`;

    if (st.status === "airborne") {
      badgeDot = M.COLORS[st.site];
      label = `${st.stage} · ${M.LABELS[st.site]}`;
      rightText = "飞行中";
    } else if (st.status === "prep") {
      label = "O01 地面换电与装货";
      rightText = `准备 ${(st.progress * 100).toFixed(0)}%`;
    } else if (st.status === "waiting") {
      label = `待命（${f.start.toFixed(1)} s 开始准备）`;
      rightText = "未出发";
    } else {
      label = `已于 ${f.back.toFixed(1)} s 安全返航`;
      rightText = "已完成";
    }

    $("#stage").innerHTML =
      `<div class="live-badge">` +
      `<span class="badge-left"><span class="dot-sw" style="background:${badgeDot}"></span>${label}</span>` +
      `<span class="sub">${rightText}</span>` +
      `</div>`;

    const segs = M.commSegments(f);
    document.querySelectorAll("[data-seg-idx]").forEach((btn) => {
      const idx = Number(btn.dataset.segIdx);
      const [a, b] = segs[idx];
      btn.classList.toggle("now", state.t >= a && state.t <= b);
    });
  }

  function selectFlight(key, jumpIntoWindow = false) {
    if (!flights[key]) return;
    state.selectedFlight = key;
    if (jumpIntoWindow) {
      const f = flights[key];
      if (state.t < f.takeoff || state.t > f.back) {
        // Jump to an interesting active point (first relay phase if any, else cruise midpoint)
        const relayPhase = f.phases.find((p) => p[2] !== "G01");
        state.t = relayPhase ? Math.min(f.back, relayPhase[0] + 1.0) : (f.takeoff + f.back) / 2;
      }
    }
    renderFlightInspector();
    renderUI();
  }

  function setTime(t) {
    state.t = Math.max(0, Math.min(M.MAX_T, Math.round(t * 10) / 10));
    renderUI();
  }

  function setPlaying(on) {
    state.playing = on;
    $("#play").setAttribute("aria-label", on ? "暂停" : "播放");
    $("#playIcon").setAttribute("d", on ? "M5 3h4.5v16H5zm7.5 0H17v16h-4.5z" : "M6 3 19 11 6 19Z");
    if (on) {
      if (state.t >= M.MAX_T - 0.1) state.t = 0;
      state.lastRaf = performance.now();
      requestAnimationFrame(tick);
    } else {
      state.lastRaf = null;
    }
  }

  function tick(now) {
    if (!state.playing) return;
    const dt = Math.min(0.1, (now - state.lastRaf) / 1000);
    state.lastRaf = now;
    const next = state.t + dt * state.speed;
    if (next >= M.MAX_T) {
      state.t = M.MAX_T;
      renderUI();
      setPlaying(false);
      return;
    }
    state.t = next;
    renderUI();
    requestAnimationFrame(tick);
  }

  // Wire up controls
  $("#play").addEventListener("click", () => setPlaying(!state.playing));
  $("#restart").addEventListener("click", () => {
    setPlaying(false);
    setTime(0);
  });
  $("#stepBack").addEventListener("click", () => {
    setPlaying(false);
    setTime(state.t - 15);
  });
  $("#stepFwd").addEventListener("click", () => {
    setPlaying(false);
    setTime(state.t + 15);
  });
  $("#seek").addEventListener("input", (e) => {
    setPlaying(false);
    setTime(parseFloat(e.target.value));
  });
  $("#speed").addEventListener("change", (e) => {
    state.speed = Number(e.target.value);
  });

  // Map layer toggles & expand
  $("#toggleLinks").addEventListener("click", (e) => {
    state.showLinks = !state.showLinks;
    e.currentTarget.setAttribute("aria-pressed", String(state.showLinks));
    renderUI();
  });
  $("#toggleRoutes").addEventListener("click", (e) => {
    state.showRoutes = !state.showRoutes;
    e.currentTarget.setAttribute("aria-pressed", String(state.showRoutes));
    renderUI();
  });
  $("#toggleTheme").addEventListener("click", (e) => {
    state.lightTheme = !state.lightTheme;
    e.currentTarget.setAttribute("aria-pressed", String(state.lightTheme));
    $("#map").classList.toggle("theme-light", state.lightTheme);
    $("#map").classList.toggle("theme-dark", !state.lightTheme);
    renderUI();
  });
  $("#expand").addEventListener("click", (e) => {
    const exp = $("#replay").classList.toggle("expanded");
    e.currentTarget.querySelector("span").textContent = exp ? "还原" : "放大";
  });

  // Moment buttons & timeline pins
  momentsEl.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-moment]");
    if (!btn) return;
    const m = M.MOMENTS.find((x) => x.id === btn.dataset.moment);
    if (!m) return;
    setPlaying(false);
    state.t = m.t;
    selectFlight(m.flight, false);
  });

  pinsEl.addEventListener("click", (e) => {
    const pin = e.target.closest("[data-pin-t]");
    if (!pin) return;
    setPlaying(false);
    state.t = parseFloat(pin.dataset.pinT);
    if (pin.dataset.pinF) selectFlight(pin.dataset.pinF, false);
    else renderUI();
  });

  // Sortie selector & clickable comm segments
  choose.addEventListener("change", () => selectFlight(choose.value, true));
  $("#prev").addEventListener("click", () => {
    const idx = (flightKeys.indexOf(state.selectedFlight) - 1 + flightKeys.length) % flightKeys.length;
    selectFlight(flightKeys[idx], true);
  });
  $("#next").addEventListener("click", () => {
    const idx = (flightKeys.indexOf(state.selectedFlight) + 1) % flightKeys.length;
    selectFlight(flightKeys[idx], true);
  });
  $("#segments").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-seg-t]");
    if (!btn) return;
    setPlaying(false);
    setTime(parseFloat(btn.dataset.segT) + 0.2);
  });

  // Gantt click & drag scrubbing
  $("#showPacks").addEventListener("change", (e) => {
    state.showPacks = e.target.checked;
    buildGantt();
    renderFlightInspector();
  });

  let scrubbing = false;
  function scrubFromEvent(e) {
    const refTrack = $("#loadChartWrap");
    const rect = refTrack.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    setTime(ratio * M.GANTT_SCALE);
  }

  $(".gantt-inner").addEventListener("pointerdown", (e) => {
    const flightBtn = e.target.closest("[data-flight-key]");
    if (flightBtn) {
      setPlaying(false);
      selectFlight(flightBtn.dataset.flightKey, true);
      return;
    }
    if (e.target.closest(".track") || e.target.closest("#loadChartWrap")) {
      setPlaying(false);
      scrubbing = true;
      scrubFromEvent(e);
    }
  });
  window.addEventListener("pointermove", (e) => {
    if (scrubbing) scrubFromEvent(e);
  });
  window.addEventListener("pointerup", () => {
    scrubbing = false;
  });

  // Paper Figures Gallery & Lightbox
  $("#galleryTabs").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-fig-idx]");
    if (!btn) return;
    selectFigure(Number(btn.dataset.figIdx));
  });

  const lightbox = $("#lightbox");
  $("#figZoomBtn").addEventListener("click", () => {
    const f = M.PAPER_FIGURES[state.activeFigIdx];
    $("#lbTitle").textContent = `${f.title}（${f.page}）`;
    $("#lbImg").src = f.src;
    $("#lbImg").alt = f.alt;
    $("#lbRaw").href = f.src;
    lightbox.showModal();
  });
  $("#lbClose").addEventListener("click", () => lightbox.close());
  lightbox.addEventListener("click", (e) => {
    if (e.target === lightbox) lightbox.close();
  });

  // Keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    if (e.target.matches("input, select, textarea") || lightbox.open) return;
    if (e.code === "Space") {
      e.preventDefault();
      setPlaying(!state.playing);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      setPlaying(false);
      setTime(state.t - 10);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      setPlaying(false);
      setTime(state.t + 10);
    } else if (e.key === "1" || e.key === "2" || e.key === "3") {
      const m = M.MOMENTS[Number(e.key) - 1];
      setPlaying(false);
      state.t = m.t;
      selectFlight(m.flight, false);
    } else if (e.key === "Escape") {
      $("#replay").classList.remove("expanded");
      $("#expand span").textContent = "放大";
    }
  });

  // Initial boot
  buildGantt();
  buildLoadChart();
  buildGallery();
  renderFlightInspector();
  renderUI();
})();
