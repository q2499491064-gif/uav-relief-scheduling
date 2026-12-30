"use strict";
const {flights, points, relays} = plan;
const $ = s => document.querySelector(s);
const color = {G01:"#7db6e0", E:"#ffbd63", W:"#55dfbf", N1:"#bdacff", ground:"#405564"};
const label = {G01:"网关直连", E:"东站", W:"西站", N1:"北站", ground:"地面准备及中继往返"};
const dot = k => '<i style="background:' + color[k] + '"></i>';
const fixed = n => n.toFixed(1);
const scale = 6400;
const pct = t => (t * 100 / scale) + "%";
const options = Object.keys(flights);
const choose = $("#choose");
choose.innerHTML = options.map(k => '<option>' + k + '</option>').join("");
$(".legend").innerHTML = Object.keys(label).map(s => '<div class="tag">' + dot(s) + label[s] + '</div>').join("");

function segments(f) {
  const parts = [];
  for (const [a,b,site] of f.phases) {
    const last = parts.at(-1);
    if (last && last[2] === site && last[1] === a) last[1] = b;
    else parts.push([a,b,site]);
  }
  return parts;
}

function row(id, cls = "") {
  const el = document.createElement("div");
  el.className = "line " + cls;
  el.innerHTML = '<div class="row-id">' + id + '</div><div class="track"></div>';
  $("#gantt").append(el);
  const track = el.lastChild;
  for (let t = 0; t <= 6000; t += 1000) {
    const tick = document.createElement("div");
    tick.className = "tick";
    tick.style.left = pct(t);
    if (cls === "axis") tick.innerHTML = "<span>" + t + "</span>";
    track.append(tick);
  }
  return track;
}

function bar(track, start, end, parts, name, key) {
  const el = document.createElement(key ? "button" : "div");
  el.className = key ? "flight" : "window";
  if (key) {
    el.dataset.key = key;
    el.setAttribute("aria-label", key + " · " + flights[key].route.join(" → "));
  }
  el.style.left = pct(start);
  el.style.width = pct(end-start);
  const pos = time => (time-start)*100/(end-start) + "%";
  for (const [a,b,site] of parts) {
    const fill = document.createElement("div");
    fill.className = "fill";
    fill.style.left = pos(a);
    fill.style.right = (end-b)*100/(end-start) + "%";
    fill.style.background = color[site];
    el.append(fill);
  }
  const text = document.createElement("span");
  text.textContent = name;
  if (key) text.dataset.short = key.slice(-2);
  text.style.left = pos((parts[0][0] + parts.at(-1)[1]) / 2);
  el.append(text);
  el.title = name + "\n" + parts.map(([a,b,s]) => label[s] + "  " + fixed(a) + " – " + fixed(b) + " s").join("\n");
  track.append(el);
}

row("秒", "axis");
for (const id of ["R01","R02"]) {
  const track = row("<em>" + id + "</em>", id === "R02" ? "relay" : "");
  for (const r of relays.filter(r => r.id === id)) {
    bar(track,r.start,r.back,[[r.ready,r.end,r.site]],label[r.site]);
  }
}
for (const id of [...new Set(Object.values(flights).map(f => f.uav))].sort()) {
  const track = row(id);
  for (const [k,f] of Object.entries(flights)) {
    if (f.uav === id) bar(track,f.start,f.back,segments(f),k,k);
  }
}

// Map published coordinates onto a local plane centred on O01. North is up.
function drawRoute(f) {
  const loc = k => [161 + (points[k][0]-points.O01[0])*1710, 158 - (points[k][1]-points.O01[1])*1858];
  const coords = route => route.map(k => loc(k).join(",")).join(" ");
  const used = new Set(f.phases.map(p => p[2]));
  let out = '<svg viewBox="0 0 310 186" role="img" aria-label="航线示意图，北向上。亮色方块为本架次使用的中继站。">' +
    '<defs><pattern id="grid" width="25" height="25" patternUnits="userSpaceOnUse"><path d="M25 0H0V25" fill="none" stroke="#203746"/></pattern></defs>' +
    '<rect width="310" height="186" fill="url(#grid)"/><path d="M18 42V21l-4 7m4-7 4 7" stroke="#94afbe" fill="none"/><text x="14" y="16" font-size="11" fill="#94afbe">N</text>';
  for (const other of Object.values(flights)) {
    out += '<polyline points="' + coords(other.route) + '" stroke="#2d4553" stroke-width="1" fill="none"/>';
  }
  out += '<polyline points="' + coords(f.route) + '" stroke="white" stroke-width="2.4" fill="none"/>';
  for (const k of Object.keys(points)) {
    const [x,y] = loc(k);
    if (k in color) {
      out += '<rect x="' + (x-4.5) + '" y="' + (y-4.5) + '" width="9" height="9" rx="1" fill="' + (used.has(k) ? color[k] : "#435563") + '"><title>' + label[k] + '</title></rect>';
    } else {
      const active = f.route.includes(k);
      out += '<circle cx="' + x + '" cy="' + y + '" r="' + (active ? 4.5 : 2.8) + '" stroke="#0e1e28" fill="' + (active ? "white" : "#718b9b") + '"><title>' + k + '</title></circle>';
    }
  }
  for (const k of new Set([...f.route,...used])) {
    if (k === "G01") continue;
    const [x,y] = loc(k);
    const anchor = x < 75 ? "start" : x > 240 ? "end" : "middle";
    const dy = k === "O01" || (k in color) ? 18 : -9;
    out += '<text x="' + x + '" y="' + (y+dy) + '" text-anchor="' + anchor + '" font-weight="600" font-size="12" fill="' + (color[k] || "#fff") + '" stroke="#0e1e28" stroke-width="3" paint-order="stroke">' + (label[k] || k) + '</text>';
  }
  return out + "</svg>";
}

function show(k) {
  const f = flights[k];
  choose.value = k;
  document.querySelectorAll("[data-key]").forEach(el => {
    const active = el.dataset.key === k;
    el.classList.toggle(el.classList.contains("flight") ? "selected" : "active",active);
    el.setAttribute("aria-pressed", String(active));
  });
  const notes = {
    T020:"北站在 4906.5 s 建链，0.1 s 后接替西站。S004 的 6 箱物资在 5317.6 s 全部交付。",
    T010:"2996.1 s，东站结束服务。西站接手 59.9 s 后，运输机恢复与网关直连。"
  };
  const handoffs = f.phases.filter(p => p[3].endsWith("交接")).map(p =>
    p[3].replace("交接","") + " 于 " + fixed(p[1]) + " s 完成交接").join("，");
  const list = segments(f).map(([a,b,s]) => '<div class="step">' + dot(s) + label[s] +
    '<time>' + fixed(a) + ' – ' + fixed(b) + ' s</time></div>').join("");
  $("#info").innerHTML = '<div class="route"><b>' + f.route.join(" → ") + '</b><span>' + f.uav + ' · ' + f.model + ' 型</span></div>' +
    drawRoute(f) + '<div class="metrics"><div>物资<b>' + f.n + ' 箱 / ' + f.kg + ' kg</b></div><div>能耗<b>' + f.energy.toFixed(2) +
    ' kWh</b></div><div>返航电量<b>' + f.soc.toFixed(2) + '%</b></div></div><div class="steps">' + list +
    '</div><p class="callout">' + (notes[k] || handoffs + "。") + '</p>';
  const scroller = $(".scroll");
  const active = $(".flight.selected");
  if (scroller.scrollWidth > scroller.clientWidth) {
    scroller.scrollLeft += active.getBoundingClientRect().left - scroller.getBoundingClientRect().left - (scroller.clientWidth-active.offsetWidth)/2;
  }
}
document.querySelectorAll("[data-key]").forEach(el => el.addEventListener("click", () => show(el.dataset.key)));
choose.addEventListener("change", () => show(choose.value));
show("T020");
