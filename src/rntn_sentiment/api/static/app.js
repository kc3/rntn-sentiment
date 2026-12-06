/* global d3 */
"use strict";

const LABELS = ["very negative", "negative", "neutral", "positive", "very positive"];
const css = getComputedStyle(document.documentElement);
const COLORS = [0, 1, 2, 3, 4].map((i) => css.getPropertyValue(`--s${i}`).trim());

const form = document.getElementById("form");
const textEl = document.getElementById("text");
const submit = document.getElementById("submit");
const result = document.getElementById("result");
const errorEl = document.getElementById("error");
const tooltip = document.getElementById("tooltip");

document.getElementById("legend").innerHTML = LABELS.map(
  (l, i) => `<li style="--c:${COLORS[i]}">${i} ${l}</li>`
).join("");

for (const btn of document.querySelectorAll(".example")) {
  btn.addEventListener("click", () => {
    textEl.value = btn.textContent;
    form.requestSubmit();
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  submit.disabled = true;
  errorEl.hidden = true;
  try {
    const body = JSON.stringify({ text: textEl.value });
    const res = await fetch("/api/predict", {
      method: "POST",
      // CloudFront signs requests to the Lambda Function URL (origin access control),
      // which requires the client to send the SHA-256 of a POST body.
      headers: { "Content-Type": "application/json", "x-amz-content-sha256": await sha256Hex(body) },
      body,
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${res.status})`);
    }
    render(await res.json());
  } catch (err) {
    errorEl.textContent = err.message;
    errorEl.hidden = false;
  } finally {
    submit.disabled = false;
  }
});

function render(data) {
  result.hidden = false;
  const nameEl = document.getElementById("label-name");
  nameEl.textContent = `${data.label_name} (${data.label})`;
  nameEl.style.color = COLORS[data.label];

  document.getElementById("bars").innerHTML = data.probabilities
    .map((p, i) => `<div class="bar" title="${LABELS[i]}: ${(p * 100).toFixed(1)}%"
        style="height:${Math.max(2, p * 56)}px;background:${COLORS[i]}"><span>${(p * 100).toFixed(0)}%</span></div>`)
    .join("");

  const notes = [];
  if (data.unknown_tokens.length) {
    notes.push(`Words not seen in training (treated as neutral): ${data.unknown_tokens.join(", ")}.`);
  }
  if (data.parser !== "stanza") notes.push("Using the fallback right-branching parser.");
  document.getElementById("notes").textContent = notes.join(" ");

  drawTree(data.tree);
}

function drawTree(treeData) {
  const root = d3.hierarchy(treeData, (d) => d.children);
  const leaves = root.leaves().length;
  const dx = 64; // horizontal spacing per leaf
  const dy = 46; // vertical spacing per level
  const margin = { top: 20, right: 30, bottom: 50, left: 30 };
  const width = Math.max(600, leaves * dx);
  const height = root.height * dy;

  d3.cluster().size([width, height])(root);

  const svg = d3.select("#tree")
    .attr("width", width + margin.left + margin.right)
    .attr("height", height + margin.top + margin.bottom);
  svg.selectAll("*").remove();
  const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);

  g.selectAll("path.link")
    .data(root.links())
    .join("path")
    .attr("class", "link")
    .attr("d", (d) => `M${d.source.x},${d.source.y}V${(d.source.y + d.target.y) / 2}H${d.target.x}V${d.target.y}`);

  const node = g.selectAll("g.node")
    .data(root.descendants())
    .join("g")
    .attr("class", "node")
    .attr("transform", (d) => `translate(${d.x},${d.y})`);

  node.append("circle")
    .attr("r", (d) => (d.depth === 0 ? 11 : 8))
    .attr("fill", (d) => COLORS[d.data.label])
    .on("mouseenter", (event, d) => showTip(event, d.data))
    .on("mousemove", moveTip)
    .on("mouseleave", () => { tooltip.hidden = true; });

  node.append("text")
    .attr("class", "label")
    .attr("text-anchor", "middle")
    .attr("dy", "0.35em")
    .text((d) => d.data.label);

  node.filter((d) => !d.children)
    .append("text")
    .attr("text-anchor", "middle")
    .attr("dy", "1.9em")
    .text((d) => d.data.word);
}

function showTip(event, d) {
  const rows = (d.probabilities || [])
    .map((p, i) => `<tr><td style="color:${COLORS[i]}">●</td><td>${LABELS[i]}</td><td>${(p * 100).toFixed(1)}%</td></tr>`)
    .join("");
  tooltip.innerHTML = `<strong>${escapeHtml(d.text)}</strong><table>${rows}</table>`;
  tooltip.hidden = false;
  moveTip(event);
}

function moveTip(event) {
  tooltip.style.left = `${Math.min(event.clientX + 14, window.innerWidth - 330)}px`;
  tooltip.style.top = `${event.clientY + 14}px`;
}

async function sha256Hex(text) {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}
