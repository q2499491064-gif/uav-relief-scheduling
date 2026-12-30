"use strict";

/**
 * Pure simulation & geometry engine for the UAV transport + relay co-scheduling replay.
 * Uses only the verified static dataset exposed on `window.plan` (built by tools/build_demo.py).
 */
const SimModel = (() => {
  const SVG_W = 850;
  const SVG_H = 642;
  const MAX_T = 6164.2;
  const GANTT_SCALE = 6400;

  const COLORS = {
    G01: "#68b5f8",
    E: "#ffb84d",
    W: "#3ee5c0",
    N1: "#f472b6",
    ground: "#3b5566",
    turnaround: "#526a7a",
    charge: "#466376",
  };

  const MODEL_COLORS = {
    A: "#38bdf8",
    B: "#fb923c",
    C: "#34d399",
  };

  const LABELS = {
    G01: "网关直连",
    E: "东站",
    W: "西站",
    N1: "北站",
    ground: "准备 / 往返",
  };

  const SHORT_SITE = {
    G01: "G01",
    E: "东站",
    W: "西站",
    N1: "北站",
  };

  const MOMENTS = [
    {
      id: "m1",
      badge: "①",
      t: 2997.0,
      flight: "T010",
      title: "中继转接 · 东站结束服务",
      short: "东站转接",
      summary:
        "东站在 2996.1 s 结束服务，R02 返航换电。正从 S012 返航的 T010 无缝切入西站中继，此时在空 7 架运输机（直连 3 架、西站 4 架），全程零中断。",
    },
    {
      id: "m2",
      badge: "②",
      t: 4626.0,
      flight: "T018",
      title: "换站途中 · 单站峰值承压",
      short: "R02 换站",
      summary:
        "R02 更换能源组件 RE03 后正飞往北站（约半程）。仅西站单独保障 5 架运输机（达单站零中断峰值 c = 5），另有 T020 刚起飞与网关直连。",
    },
    {
      id: "m3",
      badge: "③",
      t: 4907.0,
      flight: "T020",
      title: "北站就位 · T020 零缝接力",
      short: "北站建链",
      summary:
        "R02 于 4906.5 s 完成北站建链，0.1 s 后接替西站保障 T020 下降交付 S004。此时 8 架运输机全员在空（直连 4 架、中继 4 架），S004 全部 6 箱于 5317.6 s 送达。",
    },
  ];

  const PAPER_FIGURES = [
    {
      id: "7-7",
      tab: "7-7 换站接力",
      title: "图 7-7 · 换站接力的三个关键时刻",
      page: "论文第 51 页",
      src: "figures/fig-7-7.png",
      alt: "换站接力的三个关键时刻（t=2997s、4626s、4907s）",
      caption:
        "对比东站结束服务转接（2997 s）、R02 飞往北站途中西站单站支撑 5 架运输机（4626 s）及北站建链完成就位（4907 s）三个瞬时通信拓扑。",
    },
    {
      id: "7-5",
      tab: "7-5 站址与航线",
      title: "图 7-5 · 问题三联合调度方案的中继站址与通信保障",
      page: "论文第 50 页",
      src: "figures/fig-7-5.png",
      alt: "中继站址与运输航线通信保障空间分布图",
      caption:
        "基于 30 m DEM 山体阴影底图，巡航段按逐段实际通信保障方式着色，虚线表示东、西、北三座中继悬停站至网关 G01 的回传链路。",
    },
    {
      id: "7-6",
      tab: "7-6 联合时序",
      title: "图 7-6 · 中继机、能源组件与 8 架运输机联合调度时序",
      page: "论文第 50 页",
      src: "figures/fig-7-6.png",
      alt: "中继无人机、能源组件与运输机队的联合调度甘特图",
      caption:
        "上图展示两架中继机（R01、R02）与三组能源组件（RE01–RE03）的占用和充电；下图展示 8 架运输机（A/B/C 三型）架次与逐秒链路色带。",
    },
    {
      id: "4-1",
      tab: "4-1 DEM 地形",
      title: "图 4-1 · 研究区局部 30 m DEM 高程与 15 个服务区需求",
      page: "论文第 13 页",
      src: "figures/fig-4-1.png",
      alt: "镇龙乡局部 30 m DEM 地表高程与服务区需求分布图",
      caption:
        "镇龙乡山地地形高差显著，圆点面积与各服务区物资总质量成正比，航段爬升高度常为起止点高差的数倍。",
    },
    {
      id: "4-3",
      tab: "4-3 视域分析",
      title: "图 4-3 · G01 固定网关视域与离地 30 m 直连覆盖分析",
      page: "论文第 17 页",
      src: "figures/fig-4-3.png",
      alt: "G01 全景地平线仰角剖面与离地 30 m 视距覆盖图",
      caption:
        "（a）360° 全景地形地平线仰角剖面；（b）离地 30 m 可直连区域（遮挡最大距离 3.96 km），仅 S001、S006、S011 三处交接点可直连，其余 12 处均需中继。",
    },
    {
      id: "8-2",
      tab: "8-2 任务分区",
      title: "图 8-2 · 问题四原子单元、所选分区方案与中继副本拓扑",
      page: "论文第 56 页",
      src: "figures/fig-8-2.png",
      alt: "问题四 K=2 与 K=3 任务组分区及中继副本需求图",
      caption:
        "固定问题三时刻表并将共架次服务区合并为 10 个原子单元，枚举 9,841 种划分：工作量均衡约束 CV ≤ 0.5 下，分 2 组缺口 4 件（CV = 0.306），分 3 组缺口 7 件（CV = 0.399）。",
    },
    {
      id: "9-4",
      tab: "9-4 鲁棒对照",
      title: "图 9-4 · 主方案与稳健备选方案链路余量及接入容量对照",
      page: "论文第 69 页",
      src: "figures/fig-9-4.png",
      alt: "链路门限收紧中断占比曲线与单架中继接入容量上限分析",
      caption:
        "（a）全链路统一收紧 m dB 时的中断占比：主方案最小回传余量 1.10 dB，稳健备选方案提高至 5.12 dB；（b）单站并发接入上限 c 分别在 c = 5 与 c = 4 达到零中断。",
    },
  ];

  const [LON_MIN, LON_MAX, LAT_MIN, LAT_MAX] = plan.bounds;

  function project(lon, lat) {
    return [
      ((lon - LON_MIN) / (LON_MAX - LON_MIN)) * SVG_W,
      ((LAT_MAX - lat) / (LAT_MAX - LAT_MIN)) * SVG_H,
    ];
  }

  const projectedPoints = {};
  for (const [k, [lon, lat]] of Object.entries(plan.points)) {
    projectedPoints[k] = project(lon, lat);
  }

  function pointXY(name) {
    return projectedPoints[name];
  }

  // Merge consecutive phases sharing the same communication site (for Gantt & inspector)
  function commSegments(flight) {
    const parts = [];
    for (const [a, b, site] of flight.phases) {
      const last = parts[parts.length - 1];
      if (last && last[2] === site && Math.abs(last[1] - a) < 1e-6) {
        last[1] = b;
      } else {
        parts.push([a, b, site]);
      }
    }
    return parts;
  }

  // Precompute kinematic stage spans (merging split comm phases of the same physical leg stage)
  const flightKinematics = {};
  for (const [key, f] of Object.entries(plan.flights)) {
    const stages = [];
    for (const [a, b, site, stage] of f.phases) {
      const last = stages[stages.length - 1];
      if (last && last.stage === stage && Math.abs(last.end - a) < 1e-6) {
        last.end = b;
      } else {
        let action = "cruise";
        let from = "O01";
        let to = "O01";
        if (stage.endsWith("交接")) {
          action = "handoff";
          from = to = stage.slice(0, -2);
        } else if (stage.endsWith("爬升")) {
          action = "climb";
          [from, to] = stage.slice(0, -2).split("-");
        } else if (stage.endsWith("下降")) {
          action = "descend";
          [from, to] = stage.slice(0, -2).split("-");
        } else if (stage.endsWith("巡航")) {
          action = "cruise";
          [from, to] = stage.slice(0, -2).split("-");
        }
        stages.push({ start: a, end: b, stage, action, from, to });
      }
    }
    flightKinematics[key] = stages;
  }

  function findPhaseAt(flight, t) {
    const phases = flight.phases;
    for (let i = 0; i < phases.length; i++) {
      const p = phases[i];
      if (t >= p[0] && (t < p[1] || (i === phases.length - 1 && t <= p[1]))) {
        return p;
      }
    }
    return null;
  }

  function findStageAt(key, t) {
    const stages = flightKinematics[key];
    for (let i = 0; i < stages.length; i++) {
      const s = stages[i];
      if (t >= s.start && (t < s.end || (i === stages.length - 1 && t <= s.end))) {
        return s;
      }
    }
    return null;
  }

  function getFlightState(key, t) {
    const f = plan.flights[key];
    if (t < f.start) return { key, status: "waiting", active: false };
    if (t > f.back) return { key, status: "done", active: false };
    if (t < f.takeoff) {
      const [x, y] = pointXY("O01");
      return {
        key,
        uav: f.uav,
        model: f.model,
        status: "prep",
        active: false,
        x,
        y,
        site: "ground",
        stage: "地面换电与装货",
        action: "prep",
        progress: (t - f.start) / Math.max(0.1, f.takeoff - f.start),
      };
    }
    const phase = findPhaseAt(f, t) || f.phases[f.phases.length - 1];
    const st = findStageAt(key, t) || flightKinematics[key][flightKinematics[key].length - 1];
    const [x0, y0] = pointXY(st.from);
    const [x1, y1] = pointXY(st.to);
    const span = Math.max(0.1, st.end - st.start);
    const u = Math.max(0, Math.min(1, (t - st.start) / span));

    let x = x0;
    let y = y0;
    let heading = 0;
    if (st.action === "cruise") {
      x = x0 + (x1 - x0) * u;
      y = y0 + (y1 - y0) * u;
      heading = (Math.atan2(y1 - y0, x1 - x0) * 180) / Math.PI + 90;
    } else if (st.action === "climb") {
      x = x0;
      y = y0;
      heading = (Math.atan2(y1 - y0, x1 - x0) * 180) / Math.PI + 90;
    } else if (st.action === "descend") {
      x = x1;
      y = y1;
      heading = (Math.atan2(y1 - y0, x1 - x0) * 180) / Math.PI + 90;
    } else {
      x = x0;
      y = y0;
      heading = 0;
    }

    return {
      key,
      uav: f.uav,
      model: f.model,
      status: "airborne",
      active: true,
      x,
      y,
      heading,
      site: phase[2],
      stage: phase[3],
      action: st.action,
      from: st.from,
      to: st.to,
      progress: u,
    };
  }

  function getRelayState(r, t) {
    const [ox, oy] = pointXY("O01");
    const [sx, sy] = pointXY(r.site);
    if (t < r.start) return { ...r, status: "idle", x: ox, y: oy, serving: false, airborne: false };
    if (t < r.takeoff) return { ...r, status: "prep", x: ox, y: oy, serving: false, airborne: false };
    if (t < r.arrive) {
      const u = (t - r.takeoff) / Math.max(0.1, r.arrive - r.takeoff);
      return {
        ...r,
        status: "outbound",
        x: ox + (sx - ox) * u,
        y: oy + (sy - oy) * u,
        progress: u,
        serving: false,
        airborne: true,
      };
    }
    if (t < r.ready) {
      const u = (t - r.arrive) / Math.max(0.1, r.ready - r.arrive);
      return { ...r, status: "linking", x: sx, y: sy, progress: u, serving: false, airborne: true };
    }
    if (t <= r.end) {
      const u = (t - r.ready) / Math.max(0.1, r.end - r.ready);
      return { ...r, status: "serving", x: sx, y: sy, progress: u, serving: true, airborne: true };
    }
    if (t <= r.back) {
      const u = (t - r.end) / Math.max(0.1, r.back - r.end);
      return {
        ...r,
        status: "returning",
        x: sx + (ox - sx) * u,
        y: sy + (oy - sy) * u,
        progress: u,
        serving: false,
        airborne: true,
      };
    }
    if (t <= r.next) {
      return { ...r, status: "turnaround", x: ox, y: oy, serving: false, airborne: false };
    }
    return { ...r, status: "done", x: ox, y: oy, serving: false, airborne: false };
  }

  function getSnapshot(t) {
    const airborne = [];
    const prep = [];
    const linkCounts = { G01: 0, E: 0, W: 0, N1: 0 };

    for (const key of Object.keys(plan.flights)) {
      const st = getFlightState(key, t);
      if (st.active) {
        airborne.push(st);
        linkCounts[st.site] = (linkCounts[st.site] || 0) + 1;
      } else if (st.status === "prep") {
        prep.push(st);
      }
    }

    const relays = plan.relays.map((r) => getRelayState(r, t));
    const activeStations = {};
    for (const rs of relays) {
      if (rs.serving || rs.status === "linking") {
        activeStations[rs.site] = rs;
      }
    }

    let delivered = 0;
    let deliveredMed = 0;
    const areaDelivered = {};
    for (const [dt, _fk, area, cnt, medCnt] of plan.deliveries) {
      if (dt <= t) {
        delivered += cnt;
        deliveredMed += medCnt;
        areaDelivered[area] = (areaDelivered[area] || 0) + cnt;
      }
    }

    return {
      t,
      airborne,
      prep,
      relays,
      activeStations,
      linkCounts,
      directCount: linkCounts.G01,
      relayCount: linkCounts.E + linkCounts.W + linkCounts.N1,
      delivered,
      deliveredMed,
      areaDelivered,
    };
  }

  // Exact event-driven step profile for the synchronized telemetry strip chart
  function buildLoadProfile() {
    const ts = new Set([0, MAX_T]);
    for (const f of Object.values(plan.flights)) {
      for (const [a, b] of f.phases) {
        ts.add(a);
        ts.add(b);
      }
    }
    const sorted = [...ts].sort((a, b) => a - b);
    const intervals = [];
    for (let i = 0; i < sorted.length - 1; i++) {
      const t0 = sorted[i];
      const t1 = sorted[i + 1];
      if (t1 - t0 < 1e-6) continue;
      const mid = (t0 + t1) / 2;
      const c = { G01: 0, E: 0, W: 0, N1: 0 };
      for (const f of Object.values(plan.flights)) {
        if (mid < f.takeoff || mid > f.back) continue;
        const p = findPhaseAt(f, mid);
        if (p) c[p[2]]++;
      }
      intervals.push({
        t0,
        t1,
        G01: c.G01,
        E: c.E,
        W: c.W,
        N1: c.N1,
        total: c.G01 + c.E + c.W + c.N1,
        maxRelay: Math.max(c.E, c.W, c.N1),
      });
    }
    return intervals;
  }

  const loadProfile = buildLoadProfile();

  return {
    SVG_W,
    SVG_H,
    MAX_T,
    GANTT_SCALE,
    COLORS,
    MODEL_COLORS,
    LABELS,
    SHORT_SITE,
    MOMENTS,
    PAPER_FIGURES,
    pointXY,
    commSegments,
    getFlightState,
    getRelayState,
    getSnapshot,
    loadProfile,
  };
})();
