import * as ort from 'onnxruntime-web';
import { useEffect, useRef, useState } from 'react';

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/';
ort.env.wasm.numThreads = 1;

interface Point {
  x: number;
  y: number;
}

interface MdnMeta {
  z_dim: number;
  action_dim: number;
  hidden_dim: number;
  n_gaussians: number;
}

// Box-Muller transform for standard normal samples N(0, 1)
function randn(): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

// Extracts intensity-weighted red car center (x, y) in 256x256 canvas coordinates
// Uses a low threshold (0.08) + peak fallback so faint/blurry dream reconstructions remain visible
function extractCarCenter(pixelsCHW: Float32Array, scale: number): Point | null {
  const planeSize = 64 * 64;
  let sumW = 0;
  let sumX = 0;
  let sumY = 0;
  let maxRed = 0;
  let peakX = 32;
  let peakY = 32;

  for (let y = 0; y < 64; y++) {
    for (let x = 0; x < 64; x++) {
      const idx = y * 64 + x;
      const r = pixelsCHW[idx];
      const g = pixelsCHW[planeSize + idx];
      const b = pixelsCHW[2 * planeSize + idx];
      const redness = Math.max(0, r - 0.5 * (g + b));

      if (redness > maxRed) {
        maxRed = redness;
        peakX = x + 0.5;
        peakY = y + 0.5;
      }

      if (redness > 0.08) {
        const w = redness * redness;
        sumW += w;
        sumX += (x + 0.5) * w;
        sumY += (y + 0.5) * w;
      }
    }
  }

  if (maxRed < 0.1) return null;

  if (sumW > 0) {
    return {
      x: (sumX / sumW) * scale,
      y: (sumY / sumW) * scale,
    };
  }

  return {
    x: peakX * scale,
    y: peakY * scale,
  };
}

export default function MemoryDreamDemo() {
  const inputCanvasRef = useRef<HTMLCanvasElement>(null);
  const stateCanvasRef = useRef<HTMLCanvasElement>(null);
  const hiddenCanvas = useRef<HTMLCanvasElement | null>(null);

  const [models, setModels] = useState<{
    enc: ort.InferenceSession;
    dec: ort.InferenceSession;
    rnn: ort.InferenceSession;
    meta: MdnMeta;
  } | null>(null);

  const [fps, setFps] = useState(0);
  const [temperature, setTemperature] = useState(0.05);
  const [horizon, setHorizon] = useState(6);

  const tempRef = useRef(temperature);
  const horizonRef = useRef(horizon);
  useEffect(() => {
    tempRef.current = temperature;
  }, [temperature]);
  useEffect(() => {
    horizonRef.current = horizon;
  }, [horizon]);

  const physics = useRef({ x: 32.0, y: 12.0, theta: 0.0, velocity: 0.0 });
  const lstmState = useRef<{ h: Float32Array; c: Float32Array }>({
    h: new Float32Array(128),
    c: new Float32Array(128),
  });
  const keys = useRef<{ [key: string]: boolean }>({});

  useEffect(() => {
    const hc = document.createElement('canvas');
    hc.width = 64;
    hc.height = 64;
    hiddenCanvas.current = hc;

    const loadModels = async () => {
      try {
        const hfBaseUrl = 'https://huggingface.co/FloSewn/worldmodels-racecar/resolve/main';

        const fetchMeta = async (): Promise<MdnMeta> => {
          try {
            const res = await fetch(`${hfBaseUrl}/mdnrnn_meta.json`);
            if (res.ok) {
              const json = await res.json();
              return {
                z_dim: json.z_dim ?? 32,
                action_dim: json.action_dim ?? 2,
                hidden_dim: json.hidden_dim ?? 128,
                n_gaussians: json.n_gaussians ?? 5,
              };
            }
          } catch {
            // fallback below
          }
          return { z_dim: 32, action_dim: 2, hidden_dim: 128, n_gaussians: 5 };
        };

        const [enc, dec, rnn, meta] = await Promise.all([
          ort.InferenceSession.create(`${hfBaseUrl}/vae_encoder.onnx`),
          ort.InferenceSession.create(`${hfBaseUrl}/vae_decoder.onnx`),
          ort.InferenceSession.create(`${hfBaseUrl}/mdnrnn.onnx`),
          fetchMeta(),
        ]);

        // Initialize LSTM buffers with exact hidden_dim from mdnrnn_meta.json
        lstmState.current = {
          h: new Float32Array(meta.hidden_dim),
          c: new Float32Array(meta.hidden_dim),
        };

        setModels({ enc, dec, rnn, meta });
      } catch (e) {
        console.error('Error loading ONNX models from Hugging Face:', e);
      }
    };
    loadModels();
  }, []);

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      keys.current[e.key] = true;
    };
    const handleKeyUp = (e: KeyboardEvent) => {
      keys.current[e.key] = false;
    };
    const preventScroll = (e: KeyboardEvent) => {
      if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'w', 'a', 's', 'd'].includes(e.key)) {
        e.preventDefault();
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    window.addEventListener('keyup', handleKeyUp);
    window.addEventListener('keydown', preventScroll, { passive: false });

    return () => {
      window.removeEventListener('keydown', handleKeyDown);
      window.removeEventListener('keyup', handleKeyUp);
      window.removeEventListener('keydown', preventScroll);
    };
  }, []);

  const resetSimulation = () => {
    const hDim = models?.meta.hidden_dim ?? 128;
    physics.current = { x: 32.0, y: 12.0, theta: 0.0, velocity: 0.0 };
    lstmState.current = {
      h: new Float32Array(hDim),
      c: new Float32Array(hDim),
    };
  };

  useEffect(() => {
    if (!models || !hiddenCanvas.current) return;
    let isRunning = true;
    let lastTime = performance.now();
    let fpsTimer = performance.now();
    let frames = 0;

    const deltaHHistory: number[] = [];
    const entropyHistory: number[] = [];
    const MAX_HISTORY = 60;

    const FIXED_TIME_STEP = 1000 / 30;
    const NUM_DREAM_STRANDS = 4;
    const DECODE_STRIDE = 2;
    const Z_DIM = models.meta.z_dim;
    const HIDDEN_DIM = models.meta.hidden_dim;
    const N_GAUSSIANS = models.meta.n_gaussians;

    const loop = async () => {
      if (!isRunning) return;

      const now = performance.now();
      const elapsed = now - lastTime;

      if (elapsed >= FIXED_TIME_STEP) {
        lastTime = now - (elapsed % FIXED_TIME_STEP);

        // 1. Physics Step
        let steer = 0.0;
        let accel = 0.0;
        if (keys.current['ArrowUp'] || keys.current['w']) accel = 0.2;
        if (keys.current['ArrowDown'] || keys.current['s']) accel = -0.2;
        if (keys.current['ArrowLeft'] || keys.current['a']) steer = -0.8;
        if (keys.current['ArrowRight'] || keys.current['d']) steer = 0.8;

        let vel = physics.current.velocity * 0.95 + accel;
        vel = Math.max(Math.min(vel, 2.0), -2.0);
        physics.current.theta += steer * (vel * 0.1);

        const nextX = physics.current.x + vel * Math.cos(physics.current.theta);
        const nextY = physics.current.y + vel * Math.sin(physics.current.theta);
        physics.current.x = (nextX + 64.0) % 64.0;
        physics.current.y = (nextY + 64.0) % 64.0;
        physics.current.velocity = vel;

        // 2. Render 64x64 Observation
        const hCtx = hiddenCanvas.current!.getContext('2d', { willReadFrequently: true })!;
        hCtx.fillStyle = '#ffffff';
        hCtx.fillRect(0, 0, 64, 64);
        hCtx.beginPath();
        hCtx.arc(32, 32, 20, 0, 2 * Math.PI);
        hCtx.strokeStyle = '#555555';
        hCtx.lineWidth = 5;
        hCtx.stroke();

        hCtx.save();
        hCtx.translate(physics.current.x, physics.current.y);
        hCtx.rotate(physics.current.theta);
        hCtx.fillStyle = '#ff0000';
        hCtx.fillRect(-2, -1, 4, 2);
        hCtx.restore();

        // 3. Format HWC -> CHW Tensor
        const imgData = hCtx.getImageData(0, 0, 64, 64).data;
        const floatData = new Float32Array(3 * 64 * 64);
        for (let i = 0; i < 64 * 64; i++) {
          floatData[i] = imgData[i * 4] / 255.0;
          floatData[64 * 64 + i] = imgData[i * 4 + 1] / 255.0;
          floatData[2 * 64 * 64 + i] = imgData[i * 4 + 2] / 255.0;
        }

        // 4. INFERENCE: VAE Encoder (x_t -> z_t)
        const inputTensor = new ort.Tensor('float32', floatData, [1, 3, 64, 64]);
        const encResult = await models.enc.run({ input_image: inputTensor });
        const zCurrent = new Float32Array(encResult.latent_mu.data as Float32Array);

        // 5. INFERENCE: MDN-RNN Real Step (updates persistent LSTM memory h_t, c_t)
        const prevH = lstmState.current.h;
        const actionArr = new Float32Array([steer, accel]);
        const rnnStepResult = await models.rnn.run({
          z: new ort.Tensor('float32', zCurrent, [1, Z_DIM]),
          action: new ort.Tensor('float32', actionArr, [1, 2]),
          h_in: new ort.Tensor('float32', prevH, [1, 1, HIDDEN_DIM]),
          c_in: new ort.Tensor('float32', lstmState.current.c, [1, 1, HIDDEN_DIM]),
        });

        const livePi = rnnStepResult.pi.data as Float32Array;
        const liveSigma = rnnStepResult.sigma.data as Float32Array;
        const nextH = new Float32Array(rnnStepResult.h_out.data as Float32Array);
        const nextC = new Float32Array(rnnStepResult.c_out.data as Float32Array);
        lstmState.current = { h: nextH, c: nextC };

        let sumSqDiff = 0;
        for (let i = 0; i < HIDDEN_DIM; i++) {
          const diff = nextH[i] - prevH[i];
          sumSqDiff += diff * diff;
        }
        const deltaHNorm = Math.sqrt(sumSqDiff);
        deltaHHistory.push(deltaHNorm);
        if (deltaHHistory.length > MAX_HISTORY) deltaHHistory.shift();

        // 6. INFERENCE: Closed-Loop Dream Rollouts (N strands x H steps in 32D latent space)
        const tau = tempRef.current;
        const stepsH = horizonRef.current;
        const dreamLatents: Float32Array[][] = [];

        for (let s = 0; s < NUM_DREAM_STRANDS; s++) {
          let zRoll = new Float32Array(zCurrent);
          let hRoll = new Float32Array(nextH);
          let cRoll = new Float32Array(nextC);
          const strandZ: Float32Array[] = [];

          for (let t = 0; t < stepsH; t++) {
            const stepOut = await models.rnn.run({
              z: new ort.Tensor('float32', zRoll, [1, Z_DIM]),
              action: new ort.Tensor('float32', actionArr, [1, 2]),
              h_in: new ort.Tensor('float32', hRoll, [1, 1, HIDDEN_DIM]),
              c_in: new ort.Tensor('float32', cRoll, [1, 1, HIDDEN_DIM]),
            });

            const pi = stepOut.pi.data as Float32Array;
            const mu = stepOut.mu.data as Float32Array;
            const sigma = stepOut.sigma.data as Float32Array;
            hRoll = new Float32Array(stepOut.h_out.data as Float32Array);
            cRoll = new Float32Array(stepOut.c_out.data as Float32Array);

            let chosenK = 0;
            if (tau <= 1e-4) {
              let bestP = -1;
              for (let k = 0; k < N_GAUSSIANS; k++) {
                if (pi[k] > bestP) {
                  bestP = pi[k];
                  chosenK = k;
                }
              }
            } else {
              const logits = new Float32Array(N_GAUSSIANS);
              let maxLogit = -Infinity;
              for (let k = 0; k < N_GAUSSIANS; k++) {
                logits[k] = Math.log(pi[k] + 1e-8) / tau;
                if (logits[k] > maxLogit) maxLogit = logits[k];
              }
              let sumExp = 0;
              const probs = new Float32Array(N_GAUSSIANS);
              for (let k = 0; k < N_GAUSSIANS; k++) {
                probs[k] = Math.exp(logits[k] - maxLogit);
                sumExp += probs[k];
              }
              const r = Math.random() * sumExp;
              let cum = 0;
              for (let k = 0; k < N_GAUSSIANS; k++) {
                cum += probs[k];
                if (r <= cum) {
                  chosenK = k;
                  break;
                }
              }
            }

            const zNext = new Float32Array(Z_DIM);
            const sqrtTau = tau > 1e-4 ? Math.sqrt(tau) : 0;
            const kOffset = chosenK * Z_DIM;
            for (let d = 0; d < Z_DIM; d++) {
              const rawVal = mu[kOffset + d] + sqrtTau * sigma[kOffset + d] * randn();
              zNext[d] = Math.max(-3.5, Math.min(3.5, rawVal));
            }

            strandZ.push(zNext);
            zRoll = zNext;
          }
          dreamLatents.push(strandZ);
        }

        // 7. INFERENCE: Strided VAE Decode (stride = 2 -> smooth curves at ~25 FPS)
        const decodedIndices: number[] = [];
        for (let t = DECODE_STRIDE - 1; t < stepsH; t += DECODE_STRIDE) {
          decodedIndices.push(t);
        }
        if (
          decodedIndices.length === 0 ||
          decodedIndices[decodedIndices.length - 1] !== stepsH - 1
        ) {
          decodedIndices.push(stepsH - 1);
        }

        const decodedStrands: Float32Array[][] = [];
        for (let s = 0; s < NUM_DREAM_STRANDS; s++) {
          const decodedFrames: Float32Array[] = [];
          for (const tIdx of decodedIndices) {
            const dRes = await models.dec.run({
              latent_z: new ort.Tensor('float32', dreamLatents[s][tIdx], [1, Z_DIM]),
            });
            decodedFrames.push(new Float32Array(dRes.reconstruction.data as Float32Array));
          }
          decodedStrands.push(decodedFrames);
        }

        // 8. RENDERING Left Panel: Raw Observation + Sample Dream Trajectories Overlay
        const inCtx = inputCanvasRef.current?.getContext('2d');
        if (inCtx) {
          inCtx.imageSmoothingEnabled = false;
          inCtx.drawImage(hiddenCanvas.current!, 0, 0, 256, 256);

          const scale = 256 / 64;
          const startPt: Point = {
            x: physics.current.x * scale,
            y: physics.current.y * scale,
          };

          const numDecodedSteps = decodedIndices.length;

          for (let s = 0; s < NUM_DREAM_STRANDS; s++) {
            let prevPt: Point | null = startPt;
            let lastValidPt: Point | null = null;

            for (let k = 0; k < numDecodedSteps; k++) {
              const pt = extractCarCenter(decodedStrands[s][k], scale);
              if (!pt || !prevPt || Math.hypot(pt.x - prevPt.x, pt.y - prevPt.y) > 24 * scale) {
                break;
              }

              const alpha = 0.85 * (1.0 - 0.45 * ((k + 1) / numDecodedSteps));
              inCtx.strokeStyle = `rgba(245, 158, 11, ${alpha.toFixed(3)})`;
              inCtx.lineWidth = 2.2;
              inCtx.beginPath();
              inCtx.moveTo(prevPt.x, prevPt.y);
              inCtx.lineTo(pt.x, pt.y);
              inCtx.stroke();

              prevPt = pt;
              lastValidPt = pt;
            }

            if (lastValidPt) {
              inCtx.fillStyle = 'rgba(217, 119, 6, 0.95)';
              inCtx.beginPath();
              inCtx.arc(lastValidPt.x, lastValidPt.y, 2.5, 0, 2 * Math.PI);
              inCtx.fill();
            }
          }
        }

        // 9. RENDERING Right Panel: MDN Mixture Weights + Hidden State Dynamics Plot
        const stateCtx = stateCanvasRef.current?.getContext('2d');
        if (stateCtx) {
          stateCtx.fillStyle = '#0f172a';
          stateCtx.fillRect(0, 0, 256, 256);

          const piEff = new Float32Array(N_GAUSSIANS);
          if (tau <= 1e-4) {
            let bestK = 0;
            for (let k = 1; k < N_GAUSSIANS; k++) {
              if (livePi[k] > livePi[bestK]) bestK = k;
            }
            piEff[bestK] = 1.0;
          } else {
            let maxL = -Infinity;
            const logits = new Float32Array(N_GAUSSIANS);
            for (let k = 0; k < N_GAUSSIANS; k++) {
              logits[k] = Math.log(livePi[k] + 1e-8) / tau;
              if (logits[k] > maxL) maxL = logits[k];
            }
            let sumE = 0;
            for (let k = 0; k < N_GAUSSIANS; k++) {
              piEff[k] = Math.exp(logits[k] - maxL);
              sumE += piEff[k];
            }
            for (let k = 0; k < N_GAUSSIANS; k++) piEff[k] /= sumE;
          }

          let shannonH = 0;
          for (let k = 0; k < N_GAUSSIANS; k++) {
            if (piEff[k] > 1e-6) shannonH -= piEff[k] * Math.log(piEff[k]);
          }
          const normEntropy = shannonH / Math.log(N_GAUSSIANS);
          entropyHistory.push(normEntropy);
          if (entropyHistory.length > MAX_HISTORY) entropyHistory.shift();

          let topMode = 0;
          for (let k = 1; k < N_GAUSSIANS; k++) {
            if (piEff[k] > piEff[topMode]) topMode = k;
          }

          stateCtx.font = 'bold 10px ui-monospace, SFMono-Regular, Menlo, monospace';
          stateCtx.fillStyle = '#94a3b8';
          stateCtx.fillText(`MDN MIXTURE (τ = ${tau.toFixed(2)})`, 12, 18);

          const barX0 = 56;
          const maxBarW = 146;
          const barH = 11;
          const startY = 28;
          const rowGap = 18;

          for (let k = 0; k < N_GAUSSIANS; k++) {
            const y = startY + k * rowGap;
            const pVal = piEff[k];

            let meanSig = 0;
            for (let d = 0; d < Z_DIM; d++) meanSig += liveSigma[k * Z_DIM + d];
            meanSig = (meanSig / Z_DIM) * Math.sqrt(Math.max(tau, 0.05));

            stateCtx.fillStyle = '#cbd5e1';
            stateCtx.fillText(`Mode ${k + 1}`, 12, y + 9);

            stateCtx.fillStyle = '#1e293b';
            stateCtx.fillRect(barX0, y, maxBarW, barH);

            const fillW = Math.max(2, pVal * maxBarW);
            stateCtx.fillStyle = k === topMode ? '#38bdf8' : '#3b82f6';
            stateCtx.fillRect(barX0, y, fillW, barH);

            const tipX = barX0 + fillW;
            const spreadPx = Math.min(26, meanSig * 24);
            stateCtx.strokeStyle = '#fbbf24';
            stateCtx.lineWidth = 2;
            stateCtx.beginPath();
            stateCtx.moveTo(Math.max(barX0, tipX - spreadPx), y + barH / 2);
            stateCtx.lineTo(Math.min(barX0 + maxBarW, tipX + spreadPx), y + barH / 2);
            stateCtx.stroke();

            stateCtx.fillStyle = '#94a3b8';
            stateCtx.fillText(`${Math.round(pVal * 100)}%`, barX0 + maxBarW + 8, y + 9);
          }

          stateCtx.strokeStyle = '#1e293b';
          stateCtx.lineWidth = 1;
          stateCtx.beginPath();
          stateCtx.moveTo(12, 124);
          stateCtx.lineTo(244, 124);
          stateCtx.stroke();

          stateCtx.fillStyle = '#38bdf8';
          stateCtx.fillText(`‖Δh_t‖₂: ${deltaHNorm.toFixed(2)}`, 12, 140);
          stateCtx.fillStyle = '#fbbf24';
          stateCtx.fillText(`H(π): ${normEntropy.toFixed(2)}`, 148, 140);

          const plotX = 12;
          const plotY = 148;
          const plotW = 232;
          const plotH = 92;

          stateCtx.fillStyle = '#0b1120';
          stateCtx.fillRect(plotX, plotY, plotW, plotH);
          stateCtx.strokeStyle = '#1e293b';
          stateCtx.strokeRect(plotX, plotY, plotW, plotH);

          stateCtx.beginPath();
          stateCtx.moveTo(plotX, plotY + plotH / 2);
          stateCtx.lineTo(plotX + plotW, plotY + plotH / 2);
          stateCtx.stroke();

          if (entropyHistory.length > 1) {
            stateCtx.strokeStyle = '#fbbf24';
            stateCtx.lineWidth = 1.5;
            stateCtx.beginPath();
            for (let i = 0; i < entropyHistory.length; i++) {
              const px = plotX + (i / (MAX_HISTORY - 1)) * plotW;
              const py =
                plotY + plotH - Math.min(1, Math.max(0, entropyHistory[i])) * (plotH - 8) - 4;
              if (i === 0) stateCtx.moveTo(px, py);
              else stateCtx.lineTo(px, py);
            }
            stateCtx.stroke();
          }

          if (deltaHHistory.length > 1) {
            const maxScale = Math.max(3.5, ...deltaHHistory);
            stateCtx.strokeStyle = '#38bdf8';
            stateCtx.lineWidth = 2;
            stateCtx.beginPath();
            for (let i = 0; i < deltaHHistory.length; i++) {
              const px = plotX + (i / (MAX_HISTORY - 1)) * plotW;
              const normVal = Math.min(1, deltaHHistory[i] / maxScale);
              const py = plotY + plotH - normVal * (plotH - 8) - 4;
              if (i === 0) stateCtx.moveTo(px, py);
              else stateCtx.lineTo(px, py);
            }
            stateCtx.stroke();
          }
        }

        // FPS Counter
        frames++;
        if (now - fpsTimer >= 1000) {
          setFps(frames);
          frames = 0;
          fpsTimer = now;
        }
      }

      requestAnimationFrame(loop);
    };

    requestAnimationFrame(loop);
    return () => {
      isRunning = false;
    };
  }, [models]);

  const bindTouchKey = (keyName: string) => ({
    onMouseDown: () => {
      keys.current[keyName] = true;
    },
    onMouseUp: () => {
      keys.current[keyName] = false;
    },
    onMouseLeave: () => {
      keys.current[keyName] = false;
    },
    onTouchStart: (e: React.TouchEvent) => {
      e.preventDefault();
      keys.current[keyName] = true;
    },
    onTouchEnd: (e: React.TouchEvent) => {
      e.preventDefault();
      keys.current[keyName] = false;
    },
  });

  return (
    <div className="not-prose my-10 rounded-xl border border-gray-200 bg-white p-6 shadow-sm">
      {/* Top Status Bar */}
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2 font-mono text-sm text-gray-500">
        <span>Real-time World Model Forward Rollout</span>
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={resetSimulation}
            className="rounded border border-gray-200 bg-gray-50 px-2.5 py-1 text-xs text-gray-600 transition-colors hover:bg-gray-100 hover:text-gray-900"
          >
            Reset Memory
          </button>
          <span>{models ? `${fps} FPS` : 'Fetching ONNX models...'}</span>
        </div>
      </div>

      {/* 2-Panel Visualization Grid */}
      <div className="mx-auto grid max-w-2xl grid-cols-1 gap-6 md:grid-cols-2">
        {/* Panel 1: Raw Observation + Dream Rollout Trajectories */}
        <div className="flex flex-col items-center">
          <span className="mb-2 text-xs font-bold tracking-wider text-gray-400">
            OBSERVATION &amp; LATENT ROLLOUTS
          </span>
          <canvas
            ref={inputCanvasRef}
            width={256}
            height={256}
            className="rounded border border-gray-300 bg-white"
          />
          <span className="mt-2 text-xs text-gray-400">
            [W][A][S][D] to drive · Amber = Dream Samples
          </span>
        </div>

        {/* Panel 2: MDN-RNN Mixture & State Dynamics */}
        <div className="flex flex-col items-center">
          <span className="mb-2 text-xs font-bold tracking-wider text-sky-600">
            MDN-RNN DYNAMICS
          </span>
          <canvas
            ref={stateCanvasRef}
            width={256}
            height={256}
            className="rounded border border-slate-700 bg-slate-900 shadow-inner"
          />
          <span className="mt-2 text-xs text-gray-400">
            Mixture π_k, ‖Δh_t‖₂ &amp; Entropy H(π)
          </span>
        </div>
      </div>

      {/* Interactive Sliders & Touch Controls */}
      <div className="mt-6 grid grid-cols-1 gap-4 border-t border-gray-100 pt-5 sm:grid-cols-2">
        <div>
          <div className="mb-1 flex justify-between font-mono text-xs text-gray-600">
            <span>Temperature (τ) — Stochasticity</span>
            <span className="font-semibold text-gray-900">{temperature.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0.0}
            max={1.2}
            step={0.05}
            value={temperature}
            onChange={(e) => setTemperature(parseFloat(e.target.value))}
            className="w-full cursor-pointer accent-sky-600"
          />
          <div className="mt-0.5 flex justify-between text-[11px] text-gray-400">
            <span>0.00 (Deterministic)</span>
            <span>1.20 (High Spread)</span>
          </div>
        </div>

        <div>
          <div className="mb-1 flex justify-between font-mono text-xs text-gray-600">
            <span>Prediction Horizon (H) — Steps</span>
            <span className="font-semibold text-gray-900">{horizon} steps</span>
          </div>
          <input
            type="range"
            min={3}
            max={15}
            step={1}
            value={horizon}
            onChange={(e) => setHorizon(parseInt(e.target.value, 10))}
            className="w-full cursor-pointer accent-amber-600"
          />
          <div className="mt-0.5 flex justify-between text-[11px] text-gray-400">
            <span>3 steps (~0.1s)</span>
            <span>15 steps (~0.5s)</span>
          </div>
        </div>
      </div>

      {/* Mobile / Mouse On-Screen Controls */}
      <div className="mt-5 flex items-center justify-center gap-2 sm:hidden">
        <button
          type="button"
          {...bindTouchKey('ArrowLeft')}
          className="rounded-lg border border-gray-300 bg-gray-100 px-4 py-2.5 font-mono text-sm font-semibold text-gray-700 select-none active:bg-gray-200"
        >
          ◀ Left
        </button>
        <div className="flex flex-col gap-2">
          <button
            type="button"
            {...bindTouchKey('ArrowUp')}
            className="rounded-lg border border-gray-300 bg-gray-100 px-4 py-2 font-mono text-sm font-semibold text-gray-700 select-none active:bg-gray-200"
          >
            ▲ Gas
          </button>
          <button
            type="button"
            {...bindTouchKey('ArrowDown')}
            className="rounded-lg border border-gray-300 bg-gray-100 px-4 py-2 font-mono text-sm font-semibold text-gray-700 select-none active:bg-gray-200"
          >
            ▼ Brake
          </button>
        </div>
        <button
          type="button"
          {...bindTouchKey('ArrowRight')}
          className="rounded-lg border border-gray-300 bg-gray-100 px-4 py-2.5 font-mono text-sm font-semibold text-gray-700 select-none active:bg-gray-200"
        >
          Right ▶
        </button>
      </div>
    </div>
  );
}
