// The deployed scoring rule in plain JavaScript. The same as risk_score, the calibrator and local_contributions in
// src/hotel_cancellation/model.py, and the rules in decision.py. tests/test_web_model.py compares the two.
globalThis.scoreBooking = (model, booking) => {
  const parts = [];
  for (const [name, n] of Object.entries(model.numeric))
    parts.push({ feature: name, contribution: ((booking[name] - n.mean) / n.scale) * n.coef });
  for (const [name, options] of Object.entries(model.categorical))
    parts.push({ feature: name, contribution: options[booking[name]] ?? 0 });
  const logit = parts.reduce((sum, p) => sum + p.contribution, model.intercept);
  const score = 1 / (1 + Math.exp(-logit));
  parts.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
  return { score, probability: interpolate(model.calibration, score), parts };
};

// Isotonic regression predicts by straight lines between its steps, and stays flat outside them.
function interpolate({ score: xs, probability: ys }, x) {
  if (x <= xs[0]) return ys[0];
  if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
  let hi = xs.findIndex((v) => v >= x);
  if (xs[hi] === x) return ys[hi];
  const lo = hi - 1;
  return ys[lo] + ((ys[hi] - ys[lo]) * (x - xs[lo])) / (xs[hi] - xs[lo]);
}

globalThis.riskBand = (p) => (p < 0.3 ? "Low" : p < 0.5 ? "Medium" : p < 0.7 ? "High" : "Very high");
globalThis.contactValue = (p, margin, cost, success) => p * success * margin - cost;
