import { useEffect, useMemo, useState } from 'react';
import { motion } from 'framer-motion';
import { Brain, Cpu, Database, Play, Sliders, Sparkles } from 'lucide-react';
import { DATASETS, trainKMeans, trainLinear, trainLogistic } from './utils/mlEngine';

const CLUSTER_COLORS = ['#a78bfa', '#34d399', '#38bdf8', '#fbbf24'];

export default function App() {
  const [datasetId, setDatasetId] = useState('anomaly');
  const [learningRate, setLearningRate] = useState(0.25);
  const [epochs, setEpochs] = useState(120);
  const [kClusters, setKClusters] = useState(3);

  const dataset = DATASETS[datasetId];
  const [featureInputs, setFeatureInputs] = useState(() =>
    dataset.features.map((f) => f.defaultVal)
  );

  useEffect(() => {
    setFeatureInputs(DATASETS[datasetId].features.map((f) => f.defaultVal));
  }, [datasetId]);

  const model = useMemo(() => {
    if (dataset.task === 'classification') {
      return trainLogistic(dataset.rows, learningRate, epochs);
    }
    if (dataset.task === 'regression') {
      return trainLinear(dataset.rows, learningRate, epochs);
    }
    return trainKMeans(dataset.rows, kClusters);
  }, [dataset, learningRate, epochs, kClusters]);

  const prediction = useMemo(() => model.predict(featureInputs), [model, featureInputs]);

  return (
    <div className="min-h-screen bg-[#09070e] text-slate-100">
      <header className="sticky top-0 z-30 border-b border-white/10 bg-[#09070e]/85 backdrop-blur-xl">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-4 py-4 sm:px-6">
          <div className="flex items-center gap-3">
            <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-violet-400/15 text-violet-400 ring-1 ring-violet-400/30">
              <Brain className="h-5 w-5" />
            </span>
            <div>
              <h1 className="font-display text-lg font-bold tracking-tight text-white">
                NeuraScan ML
              </h1>
              <p className="font-mono text-[11px] text-violet-400">
                In-Browser ML Training &amp; Inference Studio · by Abhay Naik
              </p>
            </div>
          </div>

          <div className="flex flex-wrap gap-1.5 rounded-xl border border-white/10 bg-white/5 p-1">
            {Object.values(DATASETS).map((ds) => (
              <button
                key={ds.id}
                type="button"
                onClick={() => setDatasetId(ds.id)}
                className={`rounded-lg px-3 py-1.5 font-mono text-[11px] font-semibold transition ${
                  datasetId === ds.id
                    ? 'bg-violet-400 text-slate-950'
                    : 'text-zinc-400 hover:text-white'
                }`}
              >
                {ds.task === 'classification'
                  ? 'Classification'
                  : ds.task === 'regression'
                    ? 'Regression'
                    : 'K-Means'}
              </button>
            ))}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-6 px-4 py-8 sm:px-6">
        {/* Top Row: Dataset Info & Hyperparameters */}
        <div className="grid gap-6 lg:grid-cols-12">
          <div className="rounded-2xl border border-white/10 bg-[#100d18] p-6 lg:col-span-5">
            <div className="flex items-center gap-2 font-mono text-xs text-violet-400">
              <Sliders className="h-4 w-4" />
              Model Hyperparameters
            </div>
            <h2 className="mt-2 font-display text-lg font-bold text-white">{dataset.name}</h2>
            <p className="mt-1 font-mono text-xs text-zinc-400">
              {dataset.rows.length} samples · {dataset.features.length} features · Client-side JS math
            </p>

            <div className="mt-5 space-y-4">
              {dataset.task !== 'clustering' ? (
                <>
                  <div>
                    <div className="flex justify-between font-mono text-xs">
                      <span className="text-zinc-400">Learning Rate</span>
                      <span className="text-violet-300">{learningRate}</span>
                    </div>
                    <input
                      type="range"
                      min={0.05}
                      max={0.6}
                      step={0.05}
                      value={learningRate}
                      onChange={(e) => setLearningRate(Number(e.target.value))}
                      className="mt-2 w-full accent-violet-400"
                    />
                  </div>
                  <div>
                    <div className="flex justify-between font-mono text-xs">
                      <span className="text-zinc-400">Training Epochs</span>
                      <span className="text-violet-300">{epochs}</span>
                    </div>
                    <input
                      type="range"
                      min={20}
                      max={260}
                      step={20}
                      value={epochs}
                      onChange={(e) => setEpochs(Number(e.target.value))}
                      className="mt-2 w-full accent-violet-400"
                    />
                  </div>
                </>
              ) : (
                <div>
                  <div className="flex justify-between font-mono text-xs">
                    <span className="text-zinc-400">Clusters (K)</span>
                    <span className="text-violet-300">{kClusters}</span>
                  </div>
                  <input
                    type="range"
                    min={2}
                    max={4}
                    step={1}
                    value={kClusters}
                    onChange={(e) => setKClusters(Number(e.target.value))}
                    className="mt-2 w-full accent-violet-400"
                  />
                </div>
              )}
            </div>
          </div>

          {/* Model Performance & Loss Visualization */}
          <div className="rounded-2xl border border-white/10 bg-[#100d18] p-6 lg:col-span-7">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-2 font-mono text-xs text-emerald-400">
                <Cpu className="h-4 w-4" />
                Evaluation &amp; Convergence
              </span>
              <span className="rounded-full bg-emerald-500/15 px-2.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-300">
                TRAINED LIVE
              </span>
            </div>

            {model.type === 'classification' && (
              <div className="mt-4 grid gap-4 sm:grid-cols-2">
                <div className="space-y-3">
                  <div className="grid grid-cols-3 gap-2">
                    <MetricBox label="Accuracy" value={`${model.metrics.accuracy}%`} />
                    <MetricBox label="Precision" value={`${model.metrics.precision}%`} />
                    <MetricBox label="Recall" value={`${model.metrics.recall}%`} />
                  </div>
                  <div className="rounded-xl border border-white/10 bg-black/40 p-3">
                    <p className="mb-2 font-mono text-[10px] text-zinc-400 uppercase">
                      Confusion Matrix
                    </p>
                    <div className="grid grid-cols-2 gap-2 text-center font-mono text-xs">
                      <div className="rounded-lg bg-emerald-500/20 p-2 text-emerald-300">
                        TP: {model.metrics.matrix.tp}
                      </div>
                      <div className="rounded-lg bg-rose-500/20 p-2 text-rose-300">
                        FP: {model.metrics.matrix.fp}
                      </div>
                      <div className="rounded-lg bg-amber-500/20 p-2 text-amber-300">
                        FN: {model.metrics.matrix.fn}
                      </div>
                      <div className="rounded-lg bg-emerald-500/20 p-2 text-emerald-300">
                        TN: {model.metrics.matrix.tn}
                      </div>
                    </div>
                  </div>
                </div>
                <LossChart history={model.lossHistory} label="Log-Loss Curve" />
              </div>
            )}

            {model.type === 'regression' && (
              <div className="mt-4 grid gap-4 sm:grid-cols-2">
                <div className="space-y-3">
                  <div className="grid grid-cols-2 gap-2">
                    <MetricBox label="R² Score" value={`${model.metrics.r2}%`} />
                    <MetricBox label="RMSE" value={`$${model.metrics.rmse}`} />
                  </div>
                  <div className="rounded-xl border border-white/10 bg-black/40 p-3">
                    <p className="mb-1.5 font-mono text-[10px] text-zinc-400 uppercase">
                      Sample Actual vs Predicted
                    </p>
                    <div className="space-y-1 font-mono text-[11px]">
                      {model.points.slice(0, 4).map((pt, i) => (
                        <div key={i} className="flex justify-between text-zinc-300">
                          <span>Actual: ${pt.actual}</span>
                          <span className="text-violet-300">
                            Pred: ${pt.predicted.toFixed(0)}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
                <LossChart history={model.lossHistory} label="RMSE Convergence" />
              </div>
            )}

            {model.type === 'clustering' && (
              <div className="mt-4">
                <ClusterScatter points={model.points} />
              </div>
            )}
          </div>
        </div>

        {/* Bottom Row: Live Inference Playground */}
        <motion.section
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          className="grid gap-6 rounded-2xl border border-white/10 bg-[#100d18] p-6 lg:grid-cols-12"
        >
          <div className="space-y-4 lg:col-span-7">
            <div className="flex items-center gap-2 font-mono text-xs text-violet-400">
              <Play className="h-4 w-4" />
              Live Inference Sliders
            </div>
            <div className="grid gap-4 sm:grid-cols-2">
              {dataset.features.map((feat, idx) => (
                <div
                  key={feat.key}
                  className="rounded-xl border border-white/10 bg-black/40 p-3.5"
                >
                  <div className="flex justify-between font-mono text-xs">
                    <span className="text-zinc-300">{feat.label}</span>
                    <span className="font-bold text-violet-300">{featureInputs[idx]}</span>
                  </div>
                  <input
                    type="range"
                    min={feat.min}
                    max={feat.max}
                    step={feat.step}
                    value={featureInputs[idx] ?? feat.defaultVal}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      setFeatureInputs((prev) => prev.map((v, i) => (i === idx ? val : v)));
                    }}
                    className="mt-2.5 w-full accent-violet-400"
                  />
                </div>
              ))}
            </div>
          </div>

          <div className="flex flex-col justify-center rounded-2xl border border-violet-400/25 bg-violet-500/10 p-6 lg:col-span-5">
            <span className="inline-flex items-center gap-1.5 font-mono text-[11px] font-semibold text-violet-300 uppercase">
              <Sparkles className="h-3.5 w-3.5" />
              {dataset.targetLabel}
            </span>

            {model.type === 'classification' && (
              <div className="mt-3">
                <p
                  className={`font-display text-2xl font-bold ${
                    prediction.label === 1 ? 'text-rose-400' : 'text-emerald-400'
                  }`}
                >
                  {prediction.label === 1 ? dataset.positiveLabel : dataset.negativeLabel}
                </p>
                <p className="mt-1 font-mono text-xs text-zinc-300">
                  Anomaly probability: {(prediction.prob * 100).toFixed(1)}%
                </p>
              </div>
            )}

            {model.type === 'regression' && (
              <div className="mt-3">
                <p className="font-display text-3xl font-bold text-white">
                  ${prediction.value.toFixed(2)} / mo
                </p>
                <p className="mt-1 font-mono text-xs text-zinc-300">
                  Predicted from trained multivariate weights
                </p>
              </div>
            )}

            {model.type === 'clustering' && (
              <div className="mt-3">
                <p
                  className="font-display text-2xl font-bold"
                  style={{ color: CLUSTER_COLORS[prediction.cluster % CLUSTER_COLORS.length] }}
                >
                  Cluster #{prediction.cluster + 1}
                </p>
                <p className="mt-1 font-mono text-xs text-zinc-300">
                  Assigned to nearest normalized K-Means centroid
                </p>
              </div>
            )}

            <div className="mt-4 flex items-center gap-1.5 font-mono text-[10px] text-zinc-400">
              <Database className="h-3.5 w-3.5" />
              Instant client-side prediction on slider input
            </div>
          </div>
        </motion.section>
      </main>
    </div>
  );
}

function MetricBox({ label, value }) {
  return (
    <div className="rounded-xl border border-white/10 bg-black/40 p-2.5 text-center">
      <p className="font-mono text-[10px] text-zinc-400 uppercase">{label}</p>
      <p className="mt-1 font-display text-base font-bold text-white">{value}</p>
    </div>
  );
}

function LossChart({ history, label }) {
  const max = Math.max(...history, 0.001);
  const min = Math.min(...history, 0);
  const range = max - min || 1;
  const points = history
    .map((v, i) => {
      const x = (i / Math.max(1, history.length - 1)) * 220 + 10;
      const y = 90 - ((v - min) / range) * 70;
      return `${x},${y}`;
    })
    .join(' ');

  return (
    <div className="rounded-xl border border-white/10 bg-black/40 p-3">
      <p className="mb-1 font-mono text-[10px] text-zinc-400 uppercase">{label}</p>
      <svg viewBox="0 0 240 105" className="h-28 w-full">
        <polyline
          fill="none"
          stroke="#a78bfa"
          strokeWidth="2.5"
          strokeLinecap="round"
          strokeLinejoin="round"
          points={points}
        />
      </svg>
    </div>
  );
}

function ClusterScatter({ points }) {
  const maxX = Math.max(...points.map((p) => p.x), 1);
  const maxY = Math.max(...points.map((p) => p.y), 1);
  return (
    <div className="rounded-xl border border-white/10 bg-black/40 p-3">
      <p className="mb-1 font-mono text-[10px] text-zinc-400 uppercase">
        Requests/s (X) vs P95 Latency ms (Y)
      </p>
      <svg viewBox="0 0 320 130" className="h-36 w-full">
        {points.map((pt, idx) => {
          const cx = 16 + (pt.x / maxX) * 288;
          const cy = 114 - (pt.y / maxY) * 96;
          return (
            <circle
              key={idx}
              cx={cx}
              cy={cy}
              r="5"
              fill={CLUSTER_COLORS[pt.cluster % CLUSTER_COLORS.length]}
              fillOpacity="0.85"
            />
          );
        })}
      </svg>
    </div>
  );
}
