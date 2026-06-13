import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);

function loadPptxGen() {
  try {
    return require("pptxgenjs");
  } catch (err) {
    const legacyRoot = "C:/Users/TVKH/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/.pnpm/pptxgenjs@4.0.1/node_modules/pptxgenjs";
    if (fs.existsSync(legacyRoot)) {
      return require(legacyRoot);
    }
    throw new Error("Cannot find pptxgenjs. Install it with: npm install pptxgenjs");
  }
}

const pptxgen = loadPptxGen();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const projectRoot = path.resolve(__dirname, "..");
const outputsRoot = path.join(projectRoot, "outputs");
const metricsPath = path.join(outputsRoot, "metrics", "development_metrics.csv");
const figureDir = path.join(outputsRoot, "figures");
const outPath = path.join(projectRoot, "Midterm_Slides.pptx");

function parseCsv(filePath) {
  const text = fs.readFileSync(filePath, "utf8").trim();
  if (!text) return [];
  const lines = text.split(/\r?\n/);
  const headers = lines[0].split(",");
  return lines.slice(1).map((line) => {
    const values = line.split(",");
    const row = {};
    headers.forEach((header, index) => {
      const value = values[index] ?? "";
      const numeric = Number(value);
      row[header] = Number.isFinite(numeric) && value !== "" ? numeric : value;
    });
    return row;
  });
}

function firstExisting(row, names, fallback = 0) {
  for (const name of names) {
    if (Object.prototype.hasOwnProperty.call(row, name) && row[name] !== "") return row[name];
  }
  return fallback;
}

function mean(rows, names) {
  const values = rows.map((row) => Number(firstExisting(row, names, NaN))).filter(Number.isFinite);
  return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;
}

const metrics = parseCsv(metricsPath);
const meanAuc = mean(metrics, ["norm_auc", "raw_auc"]);
const meanPauc = mean(metrics, ["norm_pauc_0_1", "raw_pauc_0_1"]);
const meanOmega = mean(metrics, ["norm_omega_style", "raw_omega_style"]);
const hasOmega = metrics.some((row) => Object.prototype.hasOwnProperty.call(row, "norm_omega_style") || Object.prototype.hasOwnProperty.call(row, "raw_omega_style"));

const pptx = new pptxgen();
pptx.layout = "LAYOUT_WIDE";
pptx.author = "DAT301m ASD Team";
pptx.subject = "DCASE 2025 Task 2 optimized midterm progress";
pptx.title = "Optimized ASD Autoencoder Baseline";
pptx.company = "FPT University";
pptx.lang = "en-US";
pptx.theme = {
  headFontFace: "Aptos Display",
  bodyFontFace: "Aptos",
  lang: "en-US",
};

const C = {
  ink: "172033",
  muted: "64748B",
  accent: "0F766E",
  accent2: "B45309",
  line: "D8DEE9",
  bg: "F8FAFC",
  panel: "FFFFFF",
};

function addTitle(slide, kicker, title, subtitle) {
  slide.addText(kicker, { x: 0.55, y: 0.32, w: 2.8, h: 0.22, fontFace: "Aptos", fontSize: 8, bold: true, color: C.accent, margin: 0 });
  slide.addText(title, { x: 0.55, y: 0.62, w: 11.8, h: 0.52, fontFace: "Aptos Display", fontSize: 24, bold: true, color: C.ink, margin: 0 });
  if (subtitle) {
    slide.addText(subtitle, { x: 0.56, y: 1.18, w: 11.7, h: 0.34, fontSize: 10.5, color: C.muted, margin: 0 });
  }
  slide.addShape(pptx.ShapeType.line, { x: 0.55, y: 1.58, w: 12.2, h: 0, line: { color: C.line, width: 1 } });
}

function addFooter(slide, n) {
  slide.addText("DAT301m Midterm | DCASE 2025 Task 2", { x: 0.55, y: 6.95, w: 3.8, h: 0.18, fontSize: 7, color: C.muted, margin: 0 });
  slide.addText(String(n).padStart(2, "0"), { x: 12.3, y: 6.92, w: 0.45, h: 0.2, fontSize: 8, bold: true, color: C.muted, align: "right", margin: 0 });
}

function addBulletList(slide, items, x, y, w, h) {
  slide.addText(items.map((item) => ({ text: item, options: { bullet: { type: "bullet" } } })), {
    x, y, w, h, fontSize: 13, color: C.ink, breakLine: false, fit: "shrink", margin: 0.08,
    paraSpaceAfterPt: 6,
  });
}

function addMetricBox(slide, label, value, x, y, color = C.accent) {
  slide.addShape(pptx.ShapeType.rect, { x, y, w: 2.45, h: 0.88, fill: { color: "FFFFFF" }, line: { color: C.line, width: 1 }, radius: 0.08 });
  slide.addText(value, { x: x + 0.14, y: y + 0.15, w: 2.1, h: 0.34, fontSize: 20, bold: true, color, margin: 0 });
  slide.addText(label, { x: x + 0.14, y: y + 0.55, w: 2.15, h: 0.18, fontSize: 8.5, color: C.muted, margin: 0 });
}

function addImageIfExists(slide, imageName, x, y, w, h) {
  const p = path.join(figureDir, imageName);
  if (fs.existsSync(p)) {
    slide.addImage({ path: p, x, y, w, h });
  }
}

let s = 1;

{
  const slide = pptx.addSlide();
  slide.background = { color: C.bg };
  slide.addShape(pptx.ShapeType.rect, { x: 0, y: 0, w: 13.333, h: 7.5, fill: { color: C.bg }, line: { color: C.bg } });
  slide.addText("OPTIMIZED MIDTERM BASELINE", { x: 0.65, y: 0.65, w: 3.2, h: 0.22, fontSize: 8, bold: true, color: C.accent, margin: 0 });
  slide.addText("Unsupervised Anomalous Sound Detection", { x: 0.65, y: 1.0, w: 10.8, h: 0.7, fontSize: 28, bold: true, color: C.ink, margin: 0 });
  slide.addText("Log-Mel + MFCC fusion, regularized autoencoder, domain-aware reporting", { x: 0.68, y: 1.78, w: 9.8, h: 0.36, fontSize: 13, color: C.muted, margin: 0 });
  addMetricBox(slide, "development machines", String(metrics.length || 7), 0.7, 3.05);
  addMetricBox(slide, "mean AUC", meanAuc.toFixed(3), 3.35, 3.05, C.accent2);
  addMetricBox(slide, "mean pAUC@0.1", meanPauc.toFixed(3), 6.0, 3.05);
  addMetricBox(slide, hasOmega ? "mean omega-style" : "omega pending", hasOmega ? meanOmega.toFixed(3) : "rerun", 8.65, 3.05, C.accent2);
  slide.addText("Decision: keep the research scope, but replace the smoke-run trainer with the optimized reproducible trainer.", { x: 0.72, y: 4.45, w: 10.9, h: 0.36, fontSize: 15, bold: true, color: C.ink, margin: 0 });
  addFooter(slide, s++);
}

{
  const slide = pptx.addSlide();
  addTitle(slide, "WHY CHANGE", "The original run was a smoke baseline, not the final baseline.", "The largest weaknesses were data sampling, validation split, feature scaling, and lack of domain-aware metrics.");
  addBulletList(slide, [
    "Old run used 160 of 1000 normal train clips per machine and only 4 epochs.",
    "Target-domain normal clips are scarce, so random sampling plus Keras validation_split can remove them from the fit set.",
    "Per-clip dB normalization can hide absolute energy cues that matter for anomalous sounds.",
    "Overall AUC alone can hide source-versus-target domain failure."
  ], 0.78, 2.05, 11.0, 3.1);
  addFooter(slide, s++);
}

{
  const slide = pptx.addSlide();
  addTitle(slide, "OPTIMIZED PIPELINE", "The code keeps the same folder structure but improves each critical stage.", "Feature extraction, train split, autoencoder, scoring, and reporting are now controlled by CLI flags.");
  const stages = [
    ["Index", "machine, split, domain, label"],
    ["Features", "energy-preserving fusion"],
    ["Split", "keep target normal in fit"],
    ["Model", "regularized CAE"],
    ["Report", "AUC, pAUC, omega-style"]
  ];
  stages.forEach((stage, i) => {
    const x = 0.65 + i * 2.45;
    slide.addShape(pptx.ShapeType.rect, { x, y: 2.3, w: 1.95, h: 1.1, fill: { color: "FFFFFF" }, line: { color: C.line, width: 1 } });
    slide.addText(stage[0], { x: x + 0.12, y: 2.52, w: 1.7, h: 0.25, fontSize: 14, bold: true, color: C.ink, margin: 0 });
    slide.addText(stage[1], { x: x + 0.12, y: 2.88, w: 1.7, h: 0.32, fontSize: 8.5, color: C.muted, fit: "shrink", margin: 0 });
    if (i < stages.length - 1) {
      slide.addText(">", { x: x + 2.02, y: 2.65, w: 0.25, h: 0.25, fontSize: 16, bold: true, color: C.accent, margin: 0 });
    }
  });
  addBulletList(slide, [
    "Default tensor shape remains compatible with the old project: 320 frames, 128 bins, 2 channels.",
    "Ablations are now built in: fusion, logmel only, MFCC only, mean score, and top-k time score.",
    "Feature caching reduces repeated extraction time during experiments."
  ], 0.78, 4.1, 11.1, 1.7);
  addFooter(slide, s++);
}

{
  const slide = pptx.addSlide();
  addTitle(slide, "MODEL", "The optimized model is regularized instead of just larger.", "The goal is not to copy the input perfectly, but to learn robust normal-machine structure.");
  addBulletList(slide, [
    "Encoder uses Conv2D, BatchNorm, ReLU, and four downsampling stages.",
    "GaussianNoise and weight decay reduce over-copying.",
    "A 1x1 convolutional bottleneck tightens the latent representation.",
    "EarlyStopping and ReduceLROnPlateau replace the short fixed four-epoch run."
  ], 0.78, 2.0, 6.1, 2.7);
  addImageIfExists(slide, "fan_loss_curve.png", 7.05, 2.0, 4.95, 3.1);
  slide.addText("Example loss curve after rerun", { x: 7.05, y: 5.18, w: 3.2, h: 0.2, fontSize: 8.5, color: C.muted, margin: 0 });
  addFooter(slide, s++);
}

{
  const slide = pptx.addSlide();
  addTitle(slide, "RESULTS", "Metrics table is backward-compatible and domain-aware.", "After rerunning, the same CSV will contain AUC, pAUC, source AUC, target AUC, and omega-style score.");
  const tableRows = [["Machine", "AUC", "pAUC", "Omega"]];
  metrics.forEach((row) => {
    const auc = Number(firstExisting(row, ["norm_auc", "raw_auc"], 0)).toFixed(3);
    const pauc = Number(firstExisting(row, ["norm_pauc_0_1", "raw_pauc_0_1"], 0)).toFixed(3);
    const omega = hasOmega ? Number(firstExisting(row, ["norm_omega_style", "raw_omega_style"], 0)).toFixed(3) : "-";
    tableRows.push([String(row.machine_type), auc, pauc, omega]);
  });
  slide.addTable(tableRows, {
    x: 0.78, y: 1.95, w: 5.8, h: 3.9,
    border: { type: "solid", color: C.line, pt: 1 },
    fill: { color: "FFFFFF" },
    color: C.ink,
    fontFace: "Aptos",
    fontSize: 9.5,
    margin: 0.06,
    autoFit: false,
  });
  addMetricBox(slide, "mean AUC", meanAuc.toFixed(3), 7.0, 2.1);
  addMetricBox(slide, "mean pAUC@0.1", meanPauc.toFixed(3), 9.8, 2.1, C.accent2);
  addBulletList(slide, [
    "Old metrics remain readable, so reports do not break before rerun.",
    "New reruns add source and target AUC to expose domain shift.",
    "Omega-style score is computed as a harmonic mean for stricter reporting."
  ], 7.05, 3.45, 4.7, 1.8);
  addFooter(slide, s++);
}

{
  const slide = pptx.addSlide();
  addTitle(slide, "DIAGNOSTICS", "Score plots now include domain-aware distributions.", "This helps distinguish model weakness from source-target domain shift.");
  addImageIfExists(slide, "fan_score_distribution_normalized.png", 0.75, 1.95, 5.4, 3.45);
  addImageIfExists(slide, "fan_score_distribution_domain_raw.png", 6.85, 1.95, 4.6, 3.45);
  slide.addText("Normalized score distribution", { x: 0.78, y: 5.48, w: 3.5, h: 0.18, fontSize: 8.5, color: C.muted, margin: 0 });
  slide.addText("Domain-aware raw score distribution", { x: 6.85, y: 5.48, w: 3.3, h: 0.18, fontSize: 8.5, color: C.muted, margin: 0 });
  addFooter(slide, s++);
}

{
  const slide = pptx.addSlide();
  addTitle(slide, "REPRODUCTION", "One command reruns the optimized development experiment.", "Use GPU/Colab if possible because the default now uses the full train split and more epochs.");
  slide.addText("python code/train_evaluate.py run-development --machines bearing fan gearbox slider ToyCar ToyTrain valve --epochs 60 --batch-size 32 --overwrite-metrics", {
    x: 0.8, y: 2.1, w: 11.4, h: 0.9, fontFace: "Aptos Mono", fontSize: 12, color: C.ink, fill: { color: "FFFFFF" }, margin: 0.12,
    fit: "shrink"
  });
  addBulletList(slide, [
    "For a quick check, add --max-train 160 --epochs 4 --model-variant lite.",
    "For feature ablation, use --feature-mode logmel, --feature-mode mfcc, or --feature-mode fusion.",
    "For scoring ablation, compare --score-mode mean and --score-mode topk_time."
  ], 0.8, 3.45, 10.5, 2.1);
  addFooter(slide, s++);
}

await pptx.writeFile({ fileName: outPath });
console.log(outPath);
