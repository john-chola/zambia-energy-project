// Run with:  node --test tests/charts.test.js     (Node 18+, no packages needed)
const test = require("node:test");
const assert = require("node:assert/strict");
const { escapeHtml, niceTicks, buildScales, renderChartSvg, describeIndicator } = require("../static/charts.js");

const history = Array.from({ length: 10 }, (_, i) => ({ year: 2015 + i, value: 60 + i }));
const forecast = (offset = 0, withBounds = true) =>
  [2025, 2026, 2027].map((year, i) => ({
    year,
    value: 70 + i + offset,
    lower: withBounds ? 65 + i + offset : null,
    upper: withBounds ? 75 + i + offset : null,
  }));

const indicator = (overrides = {}) => ({
  indicator_name: "Test indicator (% of total)",
  unit_type: "percentage",
  history,
  forecasts: { baseline: forecast(), drought_stress: forecast() },
  model_name: "naive_last_value",
  backtest_mae: 4.73,
  stress_shock_points: 0,
  stress_method: "none",
  ...overrides,
});

test("niceTicks returns round, evenly spaced values that cover the data", () => {
  const ticks = niceTicks(47, 93);
  assert.deepEqual(ticks, [40, 50, 60, 70, 80, 90, 100]);
  assert.ok(ticks[0] <= 47 && ticks[ticks.length - 1] >= 93);
});

test("niceTicks copes with a flat series", () => {
  const ticks = niceTicks(50, 50);
  assert.ok(ticks.length >= 2);
  assert.ok(ticks[0] < 50 && ticks[ticks.length - 1] > 50);
});

test("percentage axes never go outside 0-100", () => {
  const s = buildScales(indicator({ history: [{ year: 2020, value: 99.5 }, { year: 2021, value: 99.8 }] }));
  assert.ok(s.yMax <= 100 && s.yMin >= 0);
});

test("scales map larger values higher up the chart (smaller y)", () => {
  const s = buildScales(indicator());
  assert.ok(s.y(90) < s.y(60));
  assert.ok(s.x(2025) > s.x(2015));
});

test("escapeHtml neutralises markup", () => {
  assert.equal(escapeHtml('<img src=x onerror="alert(1)">'), "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;");
});

test("a malicious indicator name cannot inject markup into the SVG", () => {
  const svg = renderChartSvg(indicator({ indicator_name: '"><script>alert(1)</script>' }));
  assert.ok(!svg.includes("<script>"));
});

test("renders observed line, baseline, band and tooltips", () => {
  const svg = renderChartSvg(indicator());
  assert.ok(svg.startsWith("<svg"));
  assert.ok(svg.includes("80% likely range"));
  assert.ok(svg.includes("(observed)"));
  assert.ok(svg.includes("baseline forecast, likely range 65.0 to 75.0"));
  assert.ok(!svg.includes("NaN"));
});

test("band is left out when the forecast has no bounds", () => {
  const svg = renderChartSvg(indicator({ forecasts: { baseline: forecast(0, false), drought_stress: [] } }));
  assert.ok(!svg.includes("80% likely range"));
});

test("stress line only appears when it differs from baseline", () => {
  assert.ok(!renderChartSvg(indicator()).includes("Drought stress"));
  const stressed = indicator({ forecasts: { baseline: forecast(), drought_stress: forecast(-8) } });
  assert.ok(renderChartSvg(stressed).includes("Drought stress"));
});

test("history-only data still renders, and no data renders nothing", () => {
  const svg = renderChartSvg(indicator({ forecasts: { baseline: [], drought_stress: [] } }));
  assert.ok(svg.startsWith("<svg") && !svg.includes("Forecast"));
  assert.equal(renderChartSvg(indicator({ history: [] })), "");
});

test("describeIndicator explains the model and the shock in words", () => {
  const text = describeIndicator(indicator({ stress_shock_points: -8.63, stress_method: "mean of the 2 worst" }));
  assert.ok(text.includes("naive_last_value") && text.includes("4.7") && text.includes("-8.6"));
  assert.ok(describeIndicator(indicator()).includes("No drought shock"));
});
