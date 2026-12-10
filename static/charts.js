"use strict";

/*
 * Tiny dependency-free chart renderer for the ZamGrid dashboard.
 *
 * Main idea: renderChartSvg(indicator) is a PURE function. It takes data and returns
 * an SVG string. It never touches the page, so it can be tested in Node and reused
 * anywhere. The page just puts the string into an element.
 *
 * Expected input (one object per indicator, see GET /chart-data):
 *   {
 *     indicator_name, unit_type,
 *     history:   [{year, value}, ...],
 *     forecasts: { baseline: [{year, value, lower, upper}], drought_stress: [...] },
 *     model_name, backtest_mae, stress_shock_points, stress_method
 *   }
 */

const CHART = {
  width: 640,
  height: 340,
  margin: { top: 20, right: 24, bottom: 64, left: 52 },
  colors: {
    observed: "#1a2430",
    baseline: "#0f52ba",
    stress: "#d9480f",
    grid: "#e4e7eb",
    axis: "#526071",
  },
};

// Anything that came from the server must be escaped before it goes into HTML/SVG text.
function escapeHtml(text) {
  const map = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  return String(text).replace(/[&<>"']/g, (ch) => map[ch]);
}

function formatNumber(value) {
  return Number(value).toFixed(1);
}

/*
 * "Nice" axis ticks: round steps like 1, 2, 5, 10, 20, 50 instead of 13.7, 27.4...
 * Returns an array of evenly spaced tick values that covers [min, max].
 */
function niceTicks(min, max, target = 5) {
  if (!(max > min)) {
    // A flat series has no range, so open one up around the value.
    const pad = Math.abs(min) * 0.05 || 1;
    min -= pad;
    max += pad;
  }
  const rough = (max - min) / target;
  const magnitude = Math.pow(10, Math.floor(Math.log10(rough)));
  const fraction = rough / magnitude;
  const niceFraction = fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 5 ? 5 : 10;
  const step = niceFraction * magnitude;

  const start = Math.floor(min / step) * step;
  const end = Math.ceil(max / step) * step;
  const count = Math.round((end - start) / step);
  return Array.from({ length: count + 1 }, (_, i) => Number((start + i * step).toFixed(10)));
}

/*
 * Work out the data ranges and axis ticks for one indicator.
 * Percentages are never drawn outside 0-100.
 */
function buildScales(indicator) {
  const history = indicator.history || [];
  const forecasts = indicator.forecasts || {};
  const forecastPoints = [...(forecasts.baseline || []), ...(forecasts.drought_stress || [])];

  const years = history.map((p) => p.year).concat(forecastPoints.map((p) => p.year));
  const values = history
    .map((p) => p.value)
    .concat(forecastPoints.flatMap((p) => [p.value, p.lower, p.upper]))
    .filter((v) => typeof v === "number" && Number.isFinite(v));

  const xMin = Math.min(...years);
  const xMax = Math.max(...years);

  let yTicks = niceTicks(Math.min(...values), Math.max(...values));
  if (indicator.unit_type === "percentage") {
    yTicks = yTicks.filter((t) => t >= 0 && t <= 100);
    if (yTicks.length < 2) yTicks = [0, 100];
  }
  const yMin = yTicks[0];
  const yMax = yTicks[yTicks.length - 1];

  const { width, height, margin } = CHART;
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;

  return {
    xMin,
    xMax,
    yMin,
    yMax,
    yTicks,
    plotWidth,
    plotHeight,
    x: (year) => margin.left + ((year - xMin) / (xMax - xMin || 1)) * plotWidth,
    y: (value) => margin.top + ((yMax - value) / (yMax - yMin || 1)) * plotHeight,
  };
}

// [[x, y], [x, y]] -> "M x y L x y"
function pathFrom(points) {
  return points.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)} ${y.toFixed(1)}`).join(" ");
}

function differsFromBaseline(stress, baseline) {
  return stress.some((p, i) => baseline[i] && Math.abs(p.value - baseline[i].value) > 0.005);
}

function renderChartSvg(indicator) {
  const history = indicator.history || [];
  if (history.length === 0) return "";

  const forecasts = indicator.forecasts || {};
  const baseline = forecasts.baseline || [];
  const stress = forecasts.drought_stress || [];
  const s = buildScales(indicator);
  const { width, height, margin, colors } = CHART;
  const unit = indicator.unit_type === "percentage" ? "%" : "";
  const last = history[history.length - 1];
  const anchor = [s.x(last.year), s.y(last.value)];

  const parts = [];

  // Background and horizontal grid with y-axis labels
  parts.push(`<rect width="${width}" height="${height}" fill="#ffffff"/>`);
  for (const tick of s.yTicks) {
    const y = s.y(tick).toFixed(1);
    parts.push(
      `<line x1="${margin.left}" x2="${width - margin.right}" y1="${y}" y2="${y}" stroke="${colors.grid}"/>`,
      `<text x="${margin.left - 8}" y="${Number(y) + 4}" text-anchor="end" fill="${colors.axis}">${tick}${unit}</text>`
    );
  }

  // x-axis labels every 5 years
  const axisY = height - margin.bottom;
  for (let year = Math.ceil(s.xMin / 5) * 5; year <= s.xMax; year += 5) {
    parts.push(
      `<text x="${s.x(year).toFixed(1)}" y="${axisY + 18}" text-anchor="middle" fill="${colors.axis}">${year}</text>`
    );
  }
  parts.push(
    `<line x1="${margin.left}" x2="${width - margin.right}" y1="${axisY}" y2="${axisY}" stroke="${colors.axis}"/>`
  );

  // Divider between observed data and forecast
  if (baseline.length > 0) {
    const dx = anchor[0].toFixed(1);
    parts.push(
      `<line x1="${dx}" x2="${dx}" y1="${margin.top}" y2="${axisY}" stroke="${colors.axis}" stroke-dasharray="2 4"/>`,
      `<text x="${Number(dx) + 6}" y="${margin.top + 10}" fill="${colors.axis}">Forecast</text>`
    );
  }

  // 80% likely range (shaded band that fans out from the last observed point)
  const hasBand = baseline.length > 0 && baseline.every((p) => p.lower != null && p.upper != null);
  if (hasBand) {
    const upper = [anchor, ...baseline.map((p) => [s.x(p.year), s.y(p.upper)])];
    const lower = [anchor, ...baseline.map((p) => [s.x(p.year), s.y(p.lower)])].reverse();
    const outline = pathFrom([...upper, ...lower]) + " Z";
    parts.push(`<path d="${outline}" fill="${colors.baseline}" fill-opacity="0.15" stroke="none"/>`);
  }

  // Observed line, then forecast lines
  parts.push(
    `<path d="${pathFrom(history.map((p) => [s.x(p.year), s.y(p.value)]))}" fill="none" stroke="${colors.observed}" stroke-width="2"/>`
  );
  if (baseline.length > 0) {
    const pts = [anchor, ...baseline.map((p) => [s.x(p.year), s.y(p.value)])];
    parts.push(
      `<path d="${pathFrom(pts)}" fill="none" stroke="${colors.baseline}" stroke-width="2" stroke-dasharray="6 4"/>`
    );
  }
  const showStress = stress.length > 0 && differsFromBaseline(stress, baseline);
  if (showStress) {
    const pts = [anchor, ...stress.map((p) => [s.x(p.year), s.y(p.value)])];
    parts.push(
      `<path d="${pathFrom(pts)}" fill="none" stroke="${colors.stress}" stroke-width="2" stroke-dasharray="3 3"/>`
    );
  }

  // Hover targets: <title> gives a native tooltip with no JavaScript needed
  for (const p of history) {
    parts.push(
      `<circle cx="${s.x(p.year).toFixed(1)}" cy="${s.y(p.value).toFixed(1)}" r="3.5" fill="${colors.observed}">` +
        `<title>${p.year}: ${formatNumber(p.value)}${unit} (observed)</title></circle>`
    );
  }
  for (const p of baseline) {
    const range = p.lower != null ? `, likely range ${formatNumber(p.lower)} to ${formatNumber(p.upper)}` : "";
    parts.push(
      `<circle cx="${s.x(p.year).toFixed(1)}" cy="${s.y(p.value).toFixed(1)}" r="3.5" fill="${colors.baseline}">` +
        `<title>${p.year}: ${formatNumber(p.value)}${unit} (baseline forecast${range})</title></circle>`
    );
  }
  if (showStress) {
    for (const p of stress) {
      parts.push(
        `<circle cx="${s.x(p.year).toFixed(1)}" cy="${s.y(p.value).toFixed(1)}" r="3.5" fill="${colors.stress}">` +
          `<title>${p.year}: ${formatNumber(p.value)}${unit} (drought stress)</title></circle>`
      );
    }
  }

  // Legend
  const legend = [{ label: "Observed", color: colors.observed, dash: "" }];
  if (baseline.length > 0) legend.push({ label: "Baseline forecast", color: colors.baseline, dash: "6 4" });
  if (hasBand) legend.push({ label: "80% likely range", color: colors.baseline, band: true });
  if (showStress) legend.push({ label: "Drought stress", color: colors.stress, dash: "3 3" });

  let lx = margin.left;
  const ly = height - 14;
  for (const item of legend) {
    if (item.band) {
      parts.push(`<rect x="${lx}" y="${ly - 9}" width="22" height="10" fill="${item.color}" fill-opacity="0.15"/>`);
    } else {
      const dash = item.dash ? ` stroke-dasharray="${item.dash}"` : "";
      parts.push(`<line x1="${lx}" x2="${lx + 22}" y1="${ly - 4}" y2="${ly - 4}" stroke="${item.color}" stroke-width="2"${dash}/>`);
    }
    parts.push(`<text x="${lx + 28}" y="${ly}" fill="${colors.axis}">${escapeHtml(item.label)}</text>`);
    lx += 28 + item.label.length * 6.4 + 16;
  }

  const label = escapeHtml(`${indicator.indicator_name || "Indicator"}: observed values and forecast`);
  return (
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${label}" ` +
    `font-family="Arial, sans-serif" font-size="11">${parts.join("")}</svg>`
  );
}

// Plain-text explanation shown under each chart (inserted with textContent, so no escaping needed).
function describeIndicator(indicator) {
  const bits = [];
  if (indicator.model_name) {
    const err = indicator.backtest_mae != null ? ` Typical past error: about ${formatNumber(indicator.backtest_mae)} points.` : "";
    bits.push(`Forecast model: ${indicator.model_name}.${err}`);
  }
  if (indicator.stress_shock_points != null) {
    if (indicator.stress_shock_points < 0) {
      bits.push(`Drought-stress shock: ${formatNumber(indicator.stress_shock_points)} points (${indicator.stress_method}).`);
    } else {
      bits.push("No drought shock applied to this indicator.");
    }
  }
  return bits.join(" ");
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { escapeHtml, niceTicks, buildScales, renderChartSvg, describeIndicator, differsFromBaseline };
}
