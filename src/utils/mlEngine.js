export const DATASETS = {
  anomaly: {
    id: 'anomaly',
    name: 'Cloud Workload Anomaly Classifier',
    task: 'classification',
    targetLabel: 'Anomaly Risk',
    positiveLabel: 'High Risk (1)',
    negativeLabel: 'Healthy (0)',
    features: [
      { key: 'cpu', label: 'CPU Usage (%)', min: 5, max: 99, step: 1, defaultVal: 72 },
      { key: 'memory', label: 'Memory Pressure (%)', min: 10, max: 99, step: 1, defaultVal: 68 },
      { key: 'errors', label: '5xx Error Rate (/min)', min: 0, max: 40, step: 1, defaultVal: 12 },
    ],
    rows: [
      [18, 25, 0, 0], [22, 30, 1, 0], [35, 42, 2, 0], [40, 38, 1, 0],
      [48, 52, 3, 0], [55, 49, 2, 0], [60, 58, 4, 0], [63, 61, 5, 0],
      [78, 82, 16, 1], [85, 88, 22, 1], [91, 92, 28, 1], [74, 79, 14, 1],
      [88, 76, 19, 1], [95, 94, 35, 1], [82, 85, 18, 1], [69, 75, 12, 1],
      [28, 35, 1, 0], [51, 55, 3, 0], [77, 81, 15, 1], [44, 46, 2, 0],
    ],
  },
  cost: {
    id: 'cost',
    name: 'Cloud Compute Cost Regression',
    task: 'regression',
    targetLabel: 'Estimated Monthly Cost ($)',
    features: [
      { key: 'vcpu', label: 'vCPU Cores', min: 2, max: 64, step: 2, defaultVal: 16 },
      { key: 'storage', label: 'SSD Storage (TB)', min: 1, max: 20, step: 1, defaultVal: 4 },
      { key: 'egress', label: 'Network Egress (TB)', min: 1, max: 15, step: 1, defaultVal: 3 },
    ],
    rows: [
      [2, 1, 1, 95], [4, 2, 1, 165], [8, 2, 2, 295], [8, 4, 3, 380],
      [16, 4, 3, 590], [16, 8, 5, 760], [24, 6, 4, 920], [32, 10, 6, 1290],
      [32, 12, 8, 1410], [48, 14, 10, 1960], [64, 18, 12, 2580], [12, 3, 2, 430],
      [20, 5, 4, 755], [40, 10, 9, 1620], [6, 2, 2, 245], [56, 16, 11, 2290],
    ],
  },
  clusters: {
    id: 'clusters',
    name: 'Traffic Latency K-Means Clustering',
    task: 'clustering',
    targetLabel: 'Cluster Segment',
    features: [
      { key: 'rps', label: 'Requests / sec', min: 50, max: 1200, step: 10, defaultVal: 450 },
      { key: 'latency', label: 'P95 Latency (ms)', min: 15, max: 450, step: 5, defaultVal: 140 },
    ],
    rows: [
      [120, 32], [180, 40], [210, 38], [150, 28], [260, 52],
      [520, 120], [610, 145], [580, 130], [650, 155], [490, 110],
      [980, 310], [1050, 345], [1120, 380], [920, 290], [1080, 360],
      [140, 35], [550, 138], [1010, 330],
    ],
  },
};

function computeStats(matrix) {
  const cols = matrix[0].length;
  const means = Array(cols).fill(0);
  const stds = Array(cols).fill(1);
  for (let c = 0; c < cols; c++) {
    const mean = matrix.reduce((s, r) => s + r[c], 0) / matrix.length;
    const variance = matrix.reduce((s, r) => s + (r[c] - mean) ** 2, 0) / matrix.length;
    means[c] = mean;
    stds[c] = Math.sqrt(variance) || 1;
  }
  return { means, stds };
}

function normalizeRow(row, means, stds) {
  return row.map((val, i) => (val - means[i]) / stds[i]);
}

function sigmoid(z) {
  return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
}

export function trainLogistic(rows, learningRate = 0.25, epochs = 120) {
  const Xraw = rows.map((r) => r.slice(0, -1));
  const y = rows.map((r) => r[r.length - 1]);
  const { means, stds } = computeStats(Xraw);
  const X = Xraw.map((r) => normalizeRow(r, means, stds));

  const dims = X[0].length;
  let weights = Array(dims).fill(0);
  let bias = 0;
  const lossHistory = [];

  for (let epoch = 0; epoch < epochs; epoch++) {
    const gradW = Array(dims).fill(0);
    let gradB = 0;
    let loss = 0;

    for (let i = 0; i < X.length; i++) {
      const z = X[i].reduce((sum, xj, j) => sum + xj * weights[j], bias);
      const pred = sigmoid(z);
      const err = pred - y[i];
      loss += -(y[i] * Math.log(pred + 1e-9) + (1 - y[i]) * Math.log(1 - pred + 1e-9));
      for (let j = 0; j < dims; j++) gradW[j] += err * X[i][j];
      gradB += err;
    }

    for (let j = 0; j < dims; j++) weights[j] -= (learningRate * gradW[j]) / X.length;
    bias -= (learningRate * gradB) / X.length;
    if (epoch % Math.max(1, Math.floor(epochs / 24)) === 0 || epoch === epochs - 1) {
      lossHistory.push(Number((loss / X.length).toFixed(4)));
    }
  }

  let tp = 0, fp = 0, tn = 0, fn = 0;
  for (let i = 0; i < X.length; i++) {
    const prob = sigmoid(X[i].reduce((sum, xj, j) => sum + xj * weights[j], bias));
    const pred = prob >= 0.5 ? 1 : 0;
    if (pred === 1 && y[i] === 1) tp++;
    else if (pred === 1 && y[i] === 0) fp++;
    else if (pred === 0 && y[i] === 0) tn++;
    else fn++;
  }

  const accuracy = (tp + tn) / X.length;
  return {
    type: 'classification',
    weights,
    bias,
    means,
    stds,
    lossHistory,
    metrics: {
      accuracy: (accuracy * 100).toFixed(1),
      precision: tp + fp ? ((tp / (tp + fp)) * 100).toFixed(1) : '100.0',
      recall: tp + fn ? ((tp / (tp + fn)) * 100).toFixed(1) : '100.0',
      matrix: { tp, fp, tn, fn },
    },
    predict(inputVals) {
      const norm = normalizeRow(inputVals, means, stds);
      const prob = sigmoid(norm.reduce((sum, xj, j) => sum + xj * weights[j], bias));
      return { prob, label: prob >= 0.5 ? 1 : 0 };
    },
  };
}

export function trainLinear(rows, learningRate = 0.18, epochs = 140) {
  const Xraw = rows.map((r) => r.slice(0, -1));
  const y = rows.map((r) => r[r.length - 1]);
  const { means, stds } = computeStats(Xraw);
  const X = Xraw.map((r) => normalizeRow(r, means, stds));

  const dims = X[0].length;
  let weights = Array(dims).fill(0);
  let bias = 0;
  const lossHistory = [];

  for (let epoch = 0; epoch < epochs; epoch++) {
    const gradW = Array(dims).fill(0);
    let gradB = 0;
    let mse = 0;

    for (let i = 0; i < X.length; i++) {
      const pred = X[i].reduce((sum, xj, j) => sum + xj * weights[j], bias);
      const err = pred - y[i];
      mse += err * err;
      for (let j = 0; j < dims; j++) gradW[j] += err * X[i][j];
      gradB += err;
    }

    for (let j = 0; j < dims; j++) weights[j] -= (learningRate * gradW[j]) / X.length;
    bias -= (learningRate * gradB) / X.length;
    if (epoch % Math.max(1, Math.floor(epochs / 24)) === 0 || epoch === epochs - 1) {
      lossHistory.push(Number(Math.sqrt(mse / X.length).toFixed(2)));
    }
  }

  const preds = X.map((row) => row.reduce((sum, xj, j) => sum + xj * weights[j], bias));
  const yMean = y.reduce((s, v) => s + v, 0) / y.length;
  const ssRes = y.reduce((s, yi, i) => s + (yi - preds[i]) ** 2, 0);
  const ssTot = y.reduce((s, yi) => s + (yi - yMean) ** 2, 0);
  const r2 = ssTot ? 1 - ssRes / ssTot : 1;
  const rmse = Math.sqrt(ssRes / y.length);

  return {
    type: 'regression',
    weights,
    bias,
    means,
    stds,
    lossHistory,
    metrics: {
      r2: Math.max(0, r2 * 100).toFixed(1),
      rmse: rmse.toFixed(1),
    },
    points: y.map((actual, i) => ({ actual, predicted: Math.max(0, preds[i]) })),
    predict(inputVals) {
      const norm = normalizeRow(inputVals, means, stds);
      const value = norm.reduce((sum, xj, j) => sum + xj * weights[j], bias);
      return { value: Math.max(0, value) };
    },
  };
}

export function trainKMeans(rows, k = 3) {
  const { means, stds } = computeStats(rows);
  const X = rows.map((r) => normalizeRow(r, means, stds));

  // Deterministic spread initialization
  let centroids = Array.from({ length: k }, (_, idx) => {
    const pick = Math.floor((idx * X.length) / k);
    return [...X[pick]];
  });

  let assignments = Array(X.length).fill(0);

  for (let iter = 0; iter < 15; iter++) {
    assignments = X.map((point) => {
      let best = 0;
      let bestDist = Infinity;
      centroids.forEach((c, ci) => {
        const d = point.reduce((s, v, j) => s + (v - c[j]) ** 2, 0);
        if (d < bestDist) {
          bestDist = d;
          best = ci;
        }
      });
      return best;
    });

    centroids = centroids.map((oldC, ci) => {
      const members = X.filter((_, idx) => assignments[idx] === ci);
      if (members.length === 0) return oldC;
      return oldC.map((_, dim) => members.reduce((s, m) => s + m[dim], 0) / members.length);
    });
  }

  return {
    type: 'clustering',
    k,
    centroids,
    means,
    stds,
    points: rows.map((raw, i) => ({ x: raw[0], y: raw[1], cluster: assignments[i] })),
    predict(inputVals) {
      const norm = normalizeRow(inputVals, means, stds);
      let best = 0;
      let bestDist = Infinity;
      centroids.forEach((c, ci) => {
        const d = norm.reduce((s, v, j) => s + (v - c[j]) ** 2, 0);
        if (d < bestDist) {
          bestDist = d;
          best = ci;
        }
      });
      return { cluster: best };
    },
  };
}
