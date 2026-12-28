// The trained model, run in plain JavaScript. No server, works offline.
(function (root) {
  const sigmoid = z => 1 / (1 + Math.exp(-z));

  // Chance that a vehicle with features x completes h more cycles.
  function logOdds(model, x, h) {
    const row = x.concat(h);
    let sum = model.base;
    for (const tree of model.trees) {
      let n = tree[0];
      while (n[0] >= 0) n = tree[row[n[0]] <= n[1] ? n[2] : n[3]];
      sum += n[1];
    }
    return sum;
  }
  const chance = (model, x, h) => sigmoid(logOdds(model, x, h));

  // Rank by chance: best go out, worst go to the workshop, the rest stay in reserve.
  function plan(chances, need, bays) {
    const order = chances.map((p, i) => i).sort((a, b) => chances[b] - chances[a]);
    const go = order.slice(0, need);
    const fix = order.slice(need).reverse().slice(0, bays);
    return { go, fix };
  }

  // How much each sensor pulls this vehicle down, by swapping in a healthy reading.
  function drivers(mr, x, h) {
    const now = logOdds(mr.model, x, h);
    return Object.keys(mr.sensors).map((s, k) => {
      const y = x.slice();
      y[1 + 2 * k] = mr.fresh[1 + 2 * k];
      y[2 + 2 * k] = mr.fresh[2 + 2 * k];
      return { name: mr.sensors[s], pull: logOdds(mr.model, y, h) - now };
    }).sort((a, b) => b.pull - a.pull);
  }

  // w = -1 is like new, 0 is today, 1 is close to failure.
  function wear(mr, x, w) {
    const to = w < 0 ? mr.fresh : mr.worn, a = Math.abs(w);
    return x.map((v, i) => i === 0 ? v : v + (to[i] - v) * a);
  }

  const api = { chance, logOdds, plan, drivers, wear };
  if (typeof module !== "undefined") module.exports = api; else root.Engine = api;
})(this);
