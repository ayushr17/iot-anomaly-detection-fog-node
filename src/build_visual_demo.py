from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from generate_sample_data import DEVICE_PROFILES


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Fog IoT Anomaly Detection Demo</title>
  <style>
    :root {
      --bg: #f7f8fb;
      --ink: #17202a;
      --muted: #657386;
      --line: #d7dde7;
      --device: #216869;
      --fog: #4169a8;
      --model: #6f4e9b;
      --cloud: #2f7d54;
      --alert: #b6403a;
      --safe: #1f8a5f;
      --warn: #c46a1b;
      --neutral: #53606f;
      --panel: #ffffff;
    }

    * {
      box-sizing: border-box;
    }

    body {
      margin: 0;
      min-height: 100vh;
      color: var(--ink);
      background: var(--bg);
      font-family: Arial, Helvetica, sans-serif;
    }

    .app {
      min-height: 100vh;
      display: grid;
      grid-template-rows: auto 1fr;
    }

    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 20px;
      padding: 18px 26px;
      border-bottom: 1px solid var(--line);
      background: var(--panel);
    }

    h1 {
      margin: 0;
      font-size: 22px;
      letter-spacing: 0;
    }

    .subtitle {
      margin: 5px 0 0;
      color: var(--muted);
      font-size: 13px;
    }

    .controls {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }

    button {
      border: 1px solid #b9c2cf;
      background: #ffffff;
      color: var(--ink);
      border-radius: 8px;
      padding: 9px 13px;
      font-size: 14px;
      cursor: pointer;
    }

    button.primary {
      border-color: #27548a;
      background: #27548a;
      color: white;
    }

    .speed-control {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px;
      border: 1px solid #b9c2cf;
      border-radius: 8px;
      background: #ffffff;
    }

    .speed-control button {
      min-width: 42px;
      padding: 7px 9px;
      border: 0;
      background: transparent;
    }

    .speed-control button.active-speed {
      background: #27548a;
      color: white;
    }

    main {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 360px;
      gap: 18px;
      padding: 18px;
    }

    .stage {
      position: relative;
      min-height: 640px;
      overflow: hidden;
      border: 1px solid var(--line);
      border-radius: 8px;
      background:
        linear-gradient(90deg, rgba(23, 32, 42, 0.04) 1px, transparent 1px),
        linear-gradient(180deg, rgba(23, 32, 42, 0.04) 1px, transparent 1px),
        #ffffff;
      background-size: 42px 42px;
    }

    .flow-line {
      position: absolute;
      height: 3px;
      background: #c3cad6;
      transform-origin: left center;
      z-index: 1;
    }

    .node {
      position: absolute;
      z-index: 2;
      width: 190px;
      min-height: 112px;
      padding: 14px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: rgba(255, 255, 255, 0.96);
      box-shadow: 0 8px 22px rgba(26, 39, 58, 0.08);
    }

    .node.active {
      outline: 3px solid rgba(39, 84, 138, 0.2);
      transform: translateY(-2px);
    }

    .node .icon {
      width: 32px;
      height: 32px;
      margin-bottom: 9px;
      display: grid;
      place-items: center;
      border-radius: 8px;
      color: white;
      font-weight: 700;
      font-size: 15px;
    }

    .node h2 {
      margin: 0 0 5px;
      font-size: 16px;
    }

    .node p {
      margin: 0;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.35;
    }

    #iot {
      left: 5%;
      top: 60px;
    }

    #fog {
      left: 38%;
      top: 60px;
    }

    #model {
      left: 38%;
      top: 312px;
    }

    #cloud {
      right: 6%;
      top: 60px;
    }

    #alert {
      right: 6%;
      top: 312px;
    }

    #iot .icon { background: var(--device); }
    #fog .icon { background: var(--fog); }
    #model .icon { background: var(--model); }
    #cloud .icon { background: var(--neutral); }
    #alert .icon { background: var(--neutral); }

    #cloud.outcome-safe .icon {
      background: var(--cloud);
    }

    #alert.outcome-suspicious .icon {
      background: var(--alert);
    }

    .chunk-layer {
      position: absolute;
      inset: 0;
      z-index: 4;
      pointer-events: none;
    }

    .chunk {
      position: absolute;
      left: 0;
      top: 0;
      width: 58px;
      height: 58px;
      border-radius: 6px;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 2px;
      background: #53606f;
      color: white;
      border: 2px solid rgba(255, 255, 255, 0.9);
      font-size: 12px;
      box-shadow: 0 10px 24px rgba(26, 39, 58, 0.26);
      transition: left 900ms ease, top 900ms ease, background 220ms ease, opacity 220ms ease;
    }

    .chunk strong {
      font-size: 16px;
      line-height: 1;
    }

    .chunk span {
      font-size: 10px;
      line-height: 1;
    }

    .chunk.safe {
      background: var(--safe);
    }

    .chunk.suspicious {
      background: var(--alert);
    }

    .chunk.waiting {
      background: var(--neutral);
    }

    .stats {
      position: absolute;
      left: 5%;
      bottom: 28px;
      display: grid;
      grid-template-columns: repeat(3, 150px);
      gap: 12px;
    }

    .stat {
      padding: 12px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: white;
    }

    .stat strong {
      display: block;
      font-size: 24px;
    }

    .stat span {
      color: var(--muted);
      font-size: 12px;
    }

    aside {
      display: grid;
      grid-template-rows: auto auto 1fr;
      gap: 14px;
    }

    .panel {
      border: 1px solid var(--line);
      border-radius: 8px;
      background: white;
      padding: 15px;
    }

    .panel h2 {
      margin: 0 0 12px;
      font-size: 16px;
    }

    .current {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }

    .metric {
      min-height: 62px;
      padding: 10px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fbfcfe;
    }

    .metric span {
      display: block;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 4px;
    }

    .metric strong {
      font-size: 16px;
    }

    .decision {
      border-left: 5px solid var(--line);
      padding: 12px;
      border-radius: 8px;
      background: #fbfcfe;
      line-height: 1.45;
      font-size: 14px;
    }

    .reason-list {
      margin: 10px 0 0;
      padding-left: 18px;
    }

    .reason-list li {
      margin: 5px 0;
    }

    .baseline {
      display: grid;
      gap: 8px;
      font-size: 13px;
      color: var(--muted);
    }

    .baseline strong {
      color: var(--ink);
    }

    .decision.safe {
      border-color: var(--safe);
    }

    .decision.suspicious {
      border-color: var(--alert);
    }

    .log {
      overflow: auto;
      max-height: 360px;
      padding-right: 4px;
    }

    .log-row {
      display: grid;
      grid-template-columns: 74px 1fr;
      gap: 8px;
      padding: 9px 0;
      border-bottom: 1px solid #edf0f5;
      font-size: 13px;
    }

    .badge {
      align-self: start;
      width: 72px;
      text-align: center;
      border-radius: 999px;
      padding: 4px 7px;
      font-size: 11px;
      font-weight: 700;
      color: white;
    }

    .badge.safe {
      background: var(--safe);
    }

    .badge.suspicious {
      background: var(--alert);
    }

    @media (max-width: 980px) {
      main {
        grid-template-columns: 1fr;
      }

      .stage {
        min-height: 720px;
      }

      #iot { left: 6%; top: 40px; }
      #fog { left: 6%; top: 205px; }
      #model { left: 6%; top: 370px; }
      #cloud { left: calc(100% - 230px); top: 205px; }
      #alert { left: calc(100% - 230px); top: 370px; }

      .stats {
        grid-template-columns: repeat(3, minmax(90px, 1fr));
        left: 6%;
        right: 6%;
      }
    }
  </style>
</head>
<body>
  <div class="app">
    <header>
      <div>
        <h1>IoT to Fog Anomaly Detection Demo</h1>
        <p class="subtitle">Device metadata is inspected at the fog node, scored by Isolation Forest, then sent to cloud or alert handling.</p>
      </div>
      <div class="controls">
        <button class="primary" id="playBtn">Start</button>
        <button id="prevBtn">Previous Step</button>
        <button id="stepBtn">Step</button>
        <button id="resetBtn">Reset</button>
        <div class="speed-control" aria-label="Playback speed">
          <button class="speedBtn" data-speed="0.5">0.5x</button>
          <button class="speedBtn active-speed" data-speed="1">1x</button>
          <button class="speedBtn" data-speed="2">2x</button>
          <button class="speedBtn" data-speed="4">4x</button>
          <button class="speedBtn" data-speed="8">8x</button>
          <button class="speedBtn" data-speed="16">16x</button>
        </div>
      </div>
    </header>

    <main>
      <section class="stage" id="stage" aria-label="System flow visualization">
        <div class="flow-line" id="lineIotFog"></div>
        <div class="flow-line" id="lineFogModel"></div>
        <div class="flow-line" id="lineModelCloud"></div>
        <div class="flow-line" id="lineModelAlert"></div>

        <article class="node" id="iot">
          <div class="icon">IoT</div>
          <h2>IoT Devices</h2>
          <p>Devices send transmission metadata such as time gap, chunks, and payload size.</p>
        </article>

        <article class="node" id="fog">
          <div class="icon">F</div>
          <h2>Fog Node</h2>
          <p>Nearby fog layer receives data first and extracts behavior features.</p>
        </article>

        <article class="node" id="model">
          <div class="icon">ML</div>
          <h2>Isolation Forest</h2>
          <p>The trained model checks whether the behavior is normal or unusual.</p>
        </article>

        <article class="node" id="cloud">
          <div class="icon">C</div>
          <h2>Cloud</h2>
          <p>Safe transmissions are forwarded for storage and processing.</p>
        </article>

        <article class="node" id="alert">
          <div class="icon">!</div>
          <h2>Alert / Block</h2>
          <p>Suspicious transmissions are logged, inspected, or blocked.</p>
        </article>

        <div class="chunk-layer" id="chunkLayer"></div>

        <div class="stats">
          <div class="stat"><strong id="totalCount">0</strong><span>processed</span></div>
          <div class="stat"><strong id="safeCount">0</strong><span>sent to cloud</span></div>
          <div class="stat"><strong id="alertCount">0</strong><span>suspicious</span></div>
        </div>
      </section>

      <aside>
        <section class="panel">
          <h2>Current Transmission</h2>
          <div class="current">
            <div class="metric"><span>Device</span><strong id="deviceId">-</strong></div>
            <div class="metric"><span>Time Interval</span><strong id="interval">-</strong></div>
            <div class="metric"><span>Chunks</span><strong id="chunks">-</strong></div>
            <div class="metric"><span>Total Size</span><strong id="size">-</strong></div>
            <div class="metric"><span>Avg Chunk</span><strong id="avg">-</strong></div>
            <div class="metric"><span>ML Score</span><strong id="score">-</strong></div>
          </div>
        </section>

        <section class="panel">
          <h2>Decision</h2>
          <div class="decision" id="decision">Press Start to begin the visual demo.</div>
        </section>

        <section class="panel">
          <h2>Normal Baseline</h2>
          <div class="baseline" id="baseline">
            <div>Select a transmission to see this device's normal range.</div>
          </div>
        </section>

        <section class="panel">
          <h2>Fog Node Log</h2>
          <div class="log" id="log"></div>
        </section>
      </aside>
    </main>
  </div>

  <script>
    const transmissions = __TRANSMISSIONS__;
    const baselines = __BASELINES__;
    const positions = {
      iot: { x: 0, y: 0 },
      fog: { x: 0, y: 0 },
      model: { x: 0, y: 0 },
      cloud: { x: 0, y: 0 },
      alert: { x: 0, y: 0 }
    };

    let index = 0;
    let phase = 0;
    let running = false;
    let busy = false;
    let timer = null;
    let total = 0;
    let safe = 0;
    let suspicious = 0;
    let currentChunks = [];
    let speedMultiplier = 1;

    const stage = document.getElementById("stage");
    const chunkLayer = document.getElementById("chunkLayer");
    const playBtn = document.getElementById("playBtn");
    const prevBtn = document.getElementById("prevBtn");
    const stepBtn = document.getElementById("stepBtn");
    const resetBtn = document.getElementById("resetBtn");
    const speedBtns = document.querySelectorAll(".speedBtn");
    const log = document.getElementById("log");
    const decision = document.getElementById("decision");

    function nodeCenter(id) {
      const node = document.getElementById(id);
      const stageBox = stage.getBoundingClientRect();
      const box = node.getBoundingClientRect();
      return {
        x: box.left - stageBox.left + box.width / 2,
        y: box.top - stageBox.top + box.height / 2
      };
    }

    function setLine(id, from, to) {
      const line = document.getElementById(id);
      const dx = to.x - from.x;
      const dy = to.y - from.y;
      line.style.left = `${from.x}px`;
      line.style.top = `${from.y}px`;
      line.style.width = `${Math.sqrt(dx * dx + dy * dy)}px`;
      line.style.transform = `rotate(${Math.atan2(dy, dx)}rad)`;
    }

    function layout() {
      Object.assign(positions.iot, nodeCenter("iot"));
      Object.assign(positions.fog, nodeCenter("fog"));
      Object.assign(positions.model, nodeCenter("model"));
      Object.assign(positions.cloud, nodeCenter("cloud"));
      Object.assign(positions.alert, nodeCenter("alert"));

      setLine("lineIotFog", positions.iot, positions.fog);
      setLine("lineFogModel", positions.fog, positions.model);
      setLine("lineModelCloud", positions.model, positions.cloud);
      setLine("lineModelAlert", positions.model, positions.alert);

      if (currentChunks.length === 0 && index < transmissions.length) {
        prepareTransmission();
      } else {
        const base =
          phase === 0 ? positions.iot :
          phase === 1 ? positions.fog :
          phase === 2 ? positions.model :
          positions[transmissions[index].prediction === "safe" ? "cloud" : "alert"];
        placeChunks(base);
      }
    }

    function sleep(ms) {
      return new Promise((resolve) => setTimeout(resolve, ms / speedMultiplier));
    }

    function activate(id) {
      document.querySelectorAll(".node").forEach((node) => node.classList.remove("active"));
      if (id) document.getElementById(id).classList.add("active");
    }

    function updateCurrent(row) {
      document.getElementById("deviceId").textContent = row.device_id;
      document.getElementById("interval").textContent = `${Number(row.time_interval).toFixed(1)} s`;
      document.getElementById("chunks").textContent = row.num_chunks;
      document.getElementById("size").textContent = `${row.total_data_size} bytes`;
      document.getElementById("avg").textContent = `${Number(row.avg_chunk_size).toFixed(1)} bytes`;
      document.getElementById("score").textContent = phase < 3 ? "not checked" : Number(row.anomaly_score).toFixed(4);
      updateBaseline(row);
    }

    function getBaseline(row) {
      return baselines[row.device_id] || {
        interval: [25, 40],
        chunks: [3, 6],
        avg_chunk: [180, 260]
      };
    }

    function updateBaseline(row) {
      const baseline = getBaseline(row);
      const totalMin = baseline.chunks[0] * baseline.avg_chunk[0];
      const totalMax = baseline.chunks[1] * baseline.avg_chunk[1];
      document.getElementById("baseline").innerHTML = `
        <div><strong>Device type:</strong> ${baseline.device_type || "IoT device"}</div>
        <div><strong>Time interval:</strong> usually ${baseline.interval[0]}-${baseline.interval[1]} seconds</div>
        <div><strong>Chunks:</strong> usually ${baseline.chunks[0]}-${baseline.chunks[1]} chunks</div>
        <div><strong>Total size:</strong> usually ${totalMin}-${totalMax} bytes</div>
        <div><strong>Avg chunk:</strong> usually ${baseline.avg_chunk[0]}-${baseline.avg_chunk[1]} bytes</div>
      `;
    }

    function positionInRange(value, min, max) {
      if (max === min) return 0.5;
      return (Number(value) - min) / (max - min);
    }

    function boundaryReason(name, value, min, max, unit) {
      const position = positionInRange(value, min, max);
      if (position >= 0.85) {
        return `${name} is technically inside the normal range, but it is very close to the high edge: ${Number(value).toFixed(1)}${unit} vs normal ${min}-${max}${unit}`;
      }
      if (position <= 0.15) {
        return `${name} is technically inside the normal range, but it is very close to the low edge: ${Number(value).toFixed(1)}${unit} vs normal ${min}-${max}${unit}`;
      }
      return "";
    }

    function updateStats() {
      document.getElementById("totalCount").textContent = total;
      document.getElementById("safeCount").textContent = safe;
      document.getElementById("alertCount").textContent = suspicious;
    }

    function completedCount() {
      return Math.max(0, Math.min(transmissions.length, index + (phase === 3 ? 1 : 0)));
    }

    function refreshProgress() {
      const completed = completedCount();
      const completedRows = transmissions.slice(0, completed);
      total = completedRows.length;
      safe = completedRows.filter((row) => row.prediction === "safe").length;
      suspicious = completedRows.filter((row) => row.prediction === "suspicious").length;
      updateStats();

      log.innerHTML = "";
      completedRows.slice().reverse().forEach((row) => addLog(row));
      prevBtn.disabled = busy || (index === 0 && phase === 0);
    }

    function chunkPosition(base, chunkIndex, totalChunks) {
      const columns = Math.min(totalChunks, 6);
      const col = chunkIndex % columns;
      const row = Math.floor(chunkIndex / columns);
      const xOffset = (col - (columns - 1) / 2) * 68;
      const yOffset = 80 + row * 70;
      return { x: base.x + xOffset, y: base.y + yOffset };
    }

    function moveChunk(chunk, position) {
      chunk.style.left = `${position.x - 29}px`;
      chunk.style.top = `${position.y - 29}px`;
    }

    function placeChunks(base) {
      currentChunks.forEach((chunk, chunkIndex) => {
        moveChunk(chunk, chunkPosition(base, chunkIndex, currentChunks.length));
      });
    }

    function prepareTransmission() {
      if (index >= transmissions.length) return;
      const row = transmissions[index];
      const chunkCount = Number(row.num_chunks);
      const avgSize = Number(row.avg_chunk_size);
      const scaledInterval = Math.min(Number(row.time_interval), 5);
      const chunkGap = scaledInterval / Math.max(chunkCount, 1);

      chunkLayer.innerHTML = "";
      currentChunks = [];
      updateCurrent(row);
      activate("iot");
      decision.className = "decision";
      decision.innerHTML = `
        <strong>Transmission ${index + 1} is ready at the IoT device.</strong>
        <div>${chunkCount} square chunks will be sent one by one to the fog node.</div>
        <div>Original interval: ${Number(row.time_interval).toFixed(1)}s. Demo-scaled interval: ${scaledInterval.toFixed(1)}s. Gap per chunk: ${chunkGap.toFixed(2)}s.</div>
      `;
      document.getElementById("cloud").classList.remove("outcome-safe");
      document.getElementById("alert").classList.remove("outcome-suspicious");
      refreshProgress();

      for (let i = 0; i < chunkCount; i += 1) {
        const chunk = document.createElement("div");
        chunk.className = "chunk waiting";
        chunk.innerHTML = `<strong>${i + 1}</strong><span>${avgSize.toFixed(1)} B</span><span>${chunkGap.toFixed(2)}s</span>`;
        chunkLayer.appendChild(chunk);
        currentChunks.push(chunk);
      }
      placeChunks(positions.iot);
    }

    function explainDecision(row) {
      const reasons = [];
      const interval = Number(row.time_interval);
      const chunks = Number(row.num_chunks);
      const size = Number(row.total_data_size);
      const avg = Number(row.avg_chunk_size);
      const baseline = getBaseline(row);
      const totalMin = baseline.chunks[0] * baseline.avg_chunk[0];
      const totalMax = baseline.chunks[1] * baseline.avg_chunk[1];
      const boundaryReasons = [
        boundaryReason("time interval", interval, baseline.interval[0], baseline.interval[1], "s"),
        boundaryReason("chunk count", chunks, baseline.chunks[0], baseline.chunks[1], ""),
        boundaryReason("total data size", size, totalMin, totalMax, " bytes"),
        boundaryReason("average chunk size", avg, baseline.avg_chunk[0], baseline.avg_chunk[1], " bytes")
      ].filter(Boolean);
      const scoreText = Number(row.anomaly_score).toFixed(4);

      if (interval < baseline.interval[0]) {
        reasons.push(`time interval is only ${interval.toFixed(1)}s, faster than this device's normal ${baseline.interval[0]}-${baseline.interval[1]}s gap`);
      } else if (interval > baseline.interval[1]) {
        reasons.push(`time interval is ${interval.toFixed(1)}s, outside this device's normal ${baseline.interval[0]}-${baseline.interval[1]}s gap`);
      }

      if (chunks < baseline.chunks[0]) {
        reasons.push(`chunk count is ${chunks}, below this device's normal ${baseline.chunks[0]}-${baseline.chunks[1]} chunks`);
      } else if (chunks > baseline.chunks[1]) {
        reasons.push(`chunk count is ${chunks}, above this device's normal ${baseline.chunks[0]}-${baseline.chunks[1]} chunks`);
      }

      if (size < totalMin) {
        reasons.push(`total size is ${size} bytes, below this device's normal ${totalMin}-${totalMax} byte range`);
      } else if (size > totalMax) {
        reasons.push(`total size is ${size} bytes, above this device's normal ${totalMin}-${totalMax} byte range`);
      }

      if (avg < baseline.avg_chunk[0]) {
        reasons.push(`average chunk size is ${avg.toFixed(1)} bytes, below this device's normal ${baseline.avg_chunk[0]}-${baseline.avg_chunk[1]} byte range`);
      } else if (avg > baseline.avg_chunk[1]) {
        reasons.push(`average chunk size is ${avg.toFixed(1)} bytes, above this device's normal ${baseline.avg_chunk[0]}-${baseline.avg_chunk[1]} byte range`);
      }

      if (row.prediction === "safe") {
        return `
          <strong>Normal behavior detected after ML scoring.</strong>
          <div>The Isolation Forest score is ${scoreText}. A positive score means the feature pattern is close enough to the learned normal behavior, so the fog node forwards ${row.device_id} to the cloud.</div>
        `;
      }

      return `
        <strong>Anomaly detected after ML scoring.</strong>
        <div>The fog node does not forward ${row.device_id} directly to the cloud because:</div>
        <ul class="reason-list">
          ${(
            reasons.length
              ? reasons
              : [
                  ...boundaryReasons,
                  `the ML score is ${scoreText}. Negative scores mean Isolation Forest isolated this feature combination quickly, so it is rare compared with this device's training data`
                ]
          ).map((reason) => `<li>${reason}</li>`).join("")}
        </ul>
        <div><strong>Score basis:</strong> Isolation Forest uses time interval, number of chunks, total data size, and average chunk size after scaling. It compares the combined pattern with normal ${baseline.device_type || "device"} transmissions.</div>
      `;
    }

    function addLog(row) {
      const entry = document.createElement("div");
      entry.className = "log-row";
      entry.innerHTML = `
        <span class="badge ${row.prediction}">${row.prediction.toUpperCase()}</span>
        <span>${row.device_id}: ${row.action} | score ${Number(row.anomaly_score).toFixed(4)}</span>
      `;
      log.prepend(entry);
    }

    async function stepOnce() {
      if (busy) return;
      if (index >= transmissions.length) {
        running = false;
        playBtn.textContent = "Start";
        return;
      }

      busy = true;
      prevBtn.disabled = true;
      stepBtn.disabled = true;
      const row = transmissions[index];

      if (currentChunks.length === 0) {
        prepareTransmission();
      }

      if (phase === 0) {
        const scaledInterval = Math.min(Number(row.time_interval), 5);
        const chunkGapMs = Math.max((scaledInterval / Math.max(Number(row.num_chunks), 1)) * 1000, 250);
        activate("fog");
        decision.className = "decision";
        decision.innerHTML = `
          <strong>Step 1: IoT device sends chunks to fog node.</strong>
          <div>Chunks move one by one. Original time interval is ${Number(row.time_interval).toFixed(1)}s, scaled to ${scaledInterval.toFixed(1)}s for this demo.</div>
        `;

        for (let i = 0; i < currentChunks.length; i += 1) {
          moveChunk(currentChunks[i], chunkPosition(positions.fog, i, currentChunks.length));
          await sleep(chunkGapMs);
        }
        phase = 1;
      } else if (phase === 1) {
        activate("model");
        decision.className = "decision";
        decision.innerHTML = `
          <strong>Step 2: Fog node forwards extracted features to ML model.</strong>
          <div>The model receives interval, chunk count, total size, and average chunk size. Still no safe/anomaly label until scoring finishes.</div>
        `;
        currentChunks.forEach((chunk, i) => {
          moveChunk(chunk, chunkPosition(positions.model, i, currentChunks.length));
        });
        await sleep(1100);
        phase = 2;
      } else if (phase === 2) {
        const isSafe = row.prediction === "safe";
        const destination = isSafe ? "cloud" : "alert";
        activate(destination);
        document.getElementById(destination).classList.add(
          isSafe ? "outcome-safe" : "outcome-suspicious"
        );
        currentChunks.forEach((chunk, i) => {
          chunk.className = `chunk ${row.prediction}`;
          moveChunk(chunk, chunkPosition(positions[destination], i, currentChunks.length));
        });

        phase = 3;
        updateCurrent(row);
        decision.className = `decision ${row.prediction}`;
        decision.innerHTML = explainDecision(row);
        refreshProgress();
        await sleep(1300);
      } else {
        index += 1;
        phase = 0;
        currentChunks = [];
        chunkLayer.innerHTML = "";
        if (running && index < transmissions.length) prepareTransmission();
      }

      prevBtn.disabled = index === 0 && phase === 0;
      stepBtn.disabled = false;
      busy = false;
    }

    function setChunksState(className, base) {
      currentChunks.forEach((chunk, i) => {
        chunk.className = `chunk ${className}`;
        moveChunk(chunk, chunkPosition(base, i, currentChunks.length));
      });
    }

    async function previousStep() {
      if (busy || (index === 0 && phase === 0)) return;

      running = false;
      playBtn.textContent = "Start";
      clearTimeout(timer);
      busy = true;
      prevBtn.disabled = true;
      stepBtn.disabled = true;

      if (phase === 0) {
        index -= 1;
        phase = 3;
        prepareTransmission();
        const row = transmissions[index];
        const destination = row.prediction === "safe" ? "cloud" : "alert";
        document.getElementById(destination).classList.add(
          row.prediction === "safe" ? "outcome-safe" : "outcome-suspicious"
        );
        activate(destination);
        setChunksState(row.prediction, positions[destination]);
        decision.className = `decision ${row.prediction}`;
        decision.innerHTML = explainDecision(row);
        updateCurrent(row);
      } else if (phase === 3) {
        const row = transmissions[index];
        phase = 2;
        document.getElementById("cloud").classList.remove("outcome-safe");
        document.getElementById("alert").classList.remove("outcome-suspicious");
        activate("model");
        setChunksState("waiting", positions.model);
        decision.className = "decision";
        decision.innerHTML = `
          <strong>Back to Step 2.</strong>
          <div>The chunks are at the Isolation Forest model. Press Step to score and route them again.</div>
        `;
        updateCurrent(row);
      } else if (phase === 2) {
        const row = transmissions[index];
        phase = 1;
        activate("fog");
        setChunksState("waiting", positions.fog);
        decision.className = "decision";
        decision.innerHTML = `
          <strong>Back to fog node.</strong>
          <div>The fog node has received the chunks. Press Step to send extracted features to the ML model.</div>
        `;
        updateCurrent(row);
      } else if (phase === 1) {
        const row = transmissions[index];
        phase = 0;
        activate("iot");
        setChunksState("waiting", positions.iot);
        const scaledInterval = Math.min(Number(row.time_interval), 5);
        const chunkGap = scaledInterval / Math.max(Number(row.num_chunks), 1);
        decision.className = "decision";
        decision.innerHTML = `
          <strong>Back to IoT device.</strong>
          <div>${row.num_chunks} square chunks are ready to be sent again.</div>
          <div>Original interval: ${Number(row.time_interval).toFixed(1)}s. Demo-scaled interval: ${scaledInterval.toFixed(1)}s. Gap per chunk: ${chunkGap.toFixed(2)}s.</div>
        `;
        updateCurrent(row);
      }

      refreshProgress();
      await sleep(250);
      prevBtn.disabled = index === 0 && phase === 0;
      stepBtn.disabled = false;
      busy = false;
    }

    async function loop() {
      if (!running) return;
      await stepOnce();
      if (running) timer = setTimeout(loop, (phase === 0 ? 1100 : 900) / speedMultiplier);
    }

    playBtn.addEventListener("click", () => {
      running = !running;
      playBtn.textContent = running ? "Pause" : "Start";
      if (running) loop();
      else clearTimeout(timer);
    });

    stepBtn.addEventListener("click", async () => {
      running = false;
      playBtn.textContent = "Start";
      clearTimeout(timer);
      await stepOnce();
    });

    prevBtn.addEventListener("click", async () => {
      await previousStep();
    });

    speedBtns.forEach((button) => {
      button.addEventListener("click", () => {
        speedMultiplier = Number(button.dataset.speed);
        speedBtns.forEach((speedButton) => speedButton.classList.remove("active-speed"));
        button.classList.add("active-speed");
      });
    });

    resetBtn.addEventListener("click", () => {
      running = false;
      busy = false;
      clearTimeout(timer);
      playBtn.textContent = "Start";
      prevBtn.disabled = true;
      stepBtn.disabled = false;
      index = 0;
      phase = 0;
      total = 0;
      safe = 0;
      suspicious = 0;
      currentChunks = [];
      chunkLayer.innerHTML = "";
      log.innerHTML = "";
      decision.className = "decision";
      decision.textContent = "Press Step to move one phase at a time, or Start for automatic playback.";
      document.getElementById("cloud").classList.remove("outcome-safe");
      document.getElementById("alert").classList.remove("outcome-suspicious");
      updateStats();
      activate(null);
      prepareTransmission();
    });

    window.addEventListener("resize", layout);
    window.addEventListener("load", layout);
  </script>
</body>
</html>
"""


def build(input_path: str, output_path: str) -> None:
    data = pd.read_csv(input_path)
    columns = [
        "device_id",
        "device_type",
        "time_interval",
        "num_chunks",
        "total_data_size",
        "avg_chunk_size",
        "prediction",
        "anomaly_score",
        "violation_count",
        "feature_violations",
        "decision_source",
        "action",
    ]
    demo_rows = data[columns].to_dict(orient="records")
    baselines = {
        profile.device_id: {
            "device_type": profile.device_type,
            "interval": list(profile.interval_range),
            "chunks": list(profile.chunks_range),
            "avg_chunk": list(profile.avg_chunk_range),
        }
        for profile in DEVICE_PROFILES
    }
    html = (
        HTML_TEMPLATE.replace("__TRANSMISSIONS__", json.dumps(demo_rows))
        .replace("__BASELINES__", json.dumps(baselines))
    )

    output = Path(output_path)
    output.write_text(html, encoding="utf-8")
    print(f"Created visual demo at {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="data/detection_results.csv",
        help="Detection results CSV produced by detect_transmissions.py",
    )
    parser.add_argument(
        "--output",
        default="fog_visual_demo.html",
        help="Standalone HTML file to create",
    )
    args = parser.parse_args()
    build(args.input, args.output)


if __name__ == "__main__":
    main()
