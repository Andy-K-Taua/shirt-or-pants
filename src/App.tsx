import { useEffect, useRef, useState } from 'react';
import { predictPants, type BinaryModel } from './model/binaryModel';
import './styles.css';

const SIZE = 128; // outline tracing resolution

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

// Work out which pixels are the item. A shadow is mostly the
// background colour scaled darker, so compare colour proportions
// rather than raw colour distance.
function findItemMask(rgba: Uint8ClampedArray): Uint8Array {
  const rs: number[] = [], gs: number[] = [], bs: number[] = [];

  for (let i = 0; i < SIZE; i++) {
    for (const idx of [i, (SIZE - 1) * SIZE + i, i * SIZE, i * SIZE + SIZE - 1]) {
      rs.push(rgba[idx * 4]);
      gs.push(rgba[idx * 4 + 1]);
      bs.push(rgba[idx * 4 + 2]);
    }
  }

  const bgR = median(rs), bgG = median(gs), bgB = median(bs);
  const bgLengthSq = bgR * bgR + bgG * bgG + bgB * bgB;
  const bgBrightness = 0.2126 * bgR + 0.7152 * bgG + 0.0722 * bgB;

  const mask = new Uint8Array(SIZE * SIZE);

  for (let i = 0; i < SIZE * SIZE; i++) {
    const r = rgba[i * 4];
    const g = rgba[i * 4 + 1];
    const b = rgba[i * 4 + 2];

    // Find the brightness scale that makes the background colour
    // match this pixel as closely as possible.
    const scale = bgLengthSq === 0
      ? 0
      : (r * bgR + g * bgG + b * bgB) / bgLengthSq;

    const dr = r - bgR * scale;
    const dg = g - bgG * scale;
    const db = b - bgB * scale;

    const colourDifference = Math.sqrt(dr * dr + dg * dg + db * db);
    const pixelLength = Math.sqrt(r * r + g * g + b * b);
    const colourRatio = colourDifference / Math.max(pixelLength, 1);

    const brightness = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const brightnessRatio = brightness / Math.max(bgBrightness, 1);

    const differentColour = colourRatio > 0.14;

    // Still catch black/grey/white items, where the colour
    // proportions may resemble the background but the brightness
    // is far beyond what a normal shadow would do.
    const extremeBrightness =
      Math.abs(brightness - bgBrightness) > 45 &&
      (brightnessRatio < 0.42 || brightnessRatio > 1.7);

    if (differentColour || extremeBrightness) mask[i] = 1;
  }

  return largestBlob(mask);
}

// Keep only the biggest connected blob, drop specks and shadows
// that aren't touching the item.
function largestBlob(mask: Uint8Array): Uint8Array {
  const seen = new Uint8Array(SIZE * SIZE);
  let best: number[] = [];

  for (let start = 0; start < SIZE * SIZE; start++) {
    if (!mask[start] || seen[start]) continue;

    const blob: number[] = [];
    const stack = [start];
    seen[start] = 1;

    while (stack.length) {
      const i = stack.pop()!;
      blob.push(i);
      const x = i % SIZE, y = Math.floor(i / SIZE);
      const neighbours = [
        x > 0 ? i - 1 : -1,
        x < SIZE - 1 ? i + 1 : -1,
        y > 0 ? i - SIZE : -1,
        y < SIZE - 1 ? i + SIZE : -1,
      ];
      for (const n of neighbours) {
        if (n >= 0 && mask[n] && !seen[n]) {
          seen[n] = 1;
          stack.push(n);
        }
      }
    }

    if (blob.length > best.length) best = blob;
  }

  const out = new Uint8Array(SIZE * SIZE);
  for (const i of best) out[i] = 1;
  return fillHoles(out);
}

// Fill enclosed gaps inside the item (e.g. a logo the same
// colour as the background). The gap between pant legs stays
// open because it connects to the border.
function fillHoles(mask: Uint8Array): Uint8Array {
  const reached = new Uint8Array(SIZE * SIZE);
  const stack: number[] = [];

  for (let i = 0; i < SIZE; i++) {
    for (const idx of [i, (SIZE - 1) * SIZE + i, i * SIZE, i * SIZE + SIZE - 1]) {
      if (!mask[idx] && !reached[idx]) {
        reached[idx] = 1;
        stack.push(idx);
      }
    }
  }

  while (stack.length) {
    const i = stack.pop()!;
    const x = i % SIZE, y = Math.floor(i / SIZE);
    const neighbours = [
      x > 0 ? i - 1 : -1,
      x < SIZE - 1 ? i + 1 : -1,
      y > 0 ? i - SIZE : -1,
      y < SIZE - 1 ? i + SIZE : -1,
    ];
    for (const n of neighbours) {
      if (n >= 0 && !mask[n] && !reached[n]) {
        reached[n] = 1;
        stack.push(n);
      }
    }
  }

  const out = new Uint8Array(mask);
  for (let i = 0; i < SIZE * SIZE; i++) {
    if (!mask[i] && !reached[i]) out[i] = 1;
  }
  return out;
}

// Silhouette -> 28x28, item scaled to 20px and centred,
// matching how Fashion-MNIST images are normalised.
function maskToModelInput(mask: Uint8Array): Float32Array | null {
  let minX = SIZE, maxX = -1, minY = SIZE, maxY = -1, count = 0;

  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      if (mask[y * SIZE + x]) {
        count++;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  // Too small = nothing there. Too big = it grabbed the background.
  if (count < SIZE * SIZE * 0.02 || count > SIZE * SIZE * 0.9) return null;

  const boxW = maxX - minX + 1;
  const boxH = maxY - minY + 1;
  const scale = 20 / Math.max(boxW, boxH);
  const newW = Math.max(1, Math.round(boxW * scale));
  const newH = Math.max(1, Math.round(boxH * scale));
  const offsetX = Math.round((28 - newW) / 2);
  const offsetY = Math.round((28 - newH) / 2);

  const out = new Float32Array(784);
  for (let y = 0; y < newH; y++) {
    for (let x = 0; x < newW; x++) {
      const srcX = minX + Math.floor(x / scale);
      const srcY = minY + Math.floor(y / scale);
      out[(offsetY + y) * 28 + (offsetX + x)] = mask[srcY * SIZE + srcX];
    }
  }
  return out;
}

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const outlineRef = useRef<HTMLCanvasElement>(null);
  const previewRef = useRef<HTMLCanvasElement>(null);

  const [model, setModel] = useState<BinaryModel | null>(null);
  const [pantsProbability, setPantsProbability] = useState<number | null>(null);
  const [message, setMessage] = useState('Loading trained weights...');

  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}model/weights.json`)
      .then((r) => {
        if (!r.ok) throw new Error();
        return r.json();
      })
      .then((weights) => {
        setModel(weights);
        setMessage('Start the camera and centre one item in the box.');
      })
      .catch(() => {
        setMessage('No trained weights yet. Run pnpm train first.');
      });
  }, []);

  async function startCamera() {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'environment' },
      audio: false,
    });

    if (videoRef.current) {
      videoRef.current.srcObject = stream;
    }
  }

  useEffect(() => {
    if (!model) return;

    let raf = 0;
    let last = 0;

    const tick = (time: number) => {
      raf = requestAnimationFrame(tick);

      if (time - last < 150) return;
      last = time;

      const video = videoRef.current;
      const canvas = canvasRef.current;
      if (!video || !canvas || video.readyState < 2) return;

      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) return;

      const side = Math.min(video.videoWidth, video.videoHeight) * 0.72;
      const sx = (video.videoWidth - side) / 2;
      const sy = (video.videoHeight - side) / 2;

      ctx.drawImage(video, sx, sy, side, side, 0, 0, SIZE, SIZE);
      const rgba = ctx.getImageData(0, 0, SIZE, SIZE).data;

      const mask = findItemMask(rgba);

      // Draw the outline: item pixels that touch non-item pixels.
      const outline = outlineRef.current;
      const octx = outline?.getContext('2d');
      if (outline && octx) {
        octx.clearRect(0, 0, SIZE, SIZE);
        octx.fillStyle = '#4ade80';
        for (let y = 0; y < SIZE; y++) {
          for (let x = 0; x < SIZE; x++) {
            if (!mask[y * SIZE + x]) continue;
            const isEdge =
              x === 0 || y === 0 || x === SIZE - 1 || y === SIZE - 1 ||
              !mask[y * SIZE + x - 1] || !mask[y * SIZE + x + 1] ||
              !mask[(y - 1) * SIZE + x] || !mask[(y + 1) * SIZE + x];
            if (isEdge) octx.fillRect(x, y, 1, 1);
          }
        }
      }

      const input = maskToModelInput(mask);
      if (!input) {
        setPantsProbability(null);
        setMessage('No clear outline. Use a plain background that contrasts with the item.');
        return;
      }

      setPantsProbability(predictPants(model, input));

      // Show the block being guessed from.
      const preview = previewRef.current;
      const pctx = preview?.getContext('2d');
      if (preview && pctx) {
        const img = pctx.createImageData(28, 28);
        for (let i = 0; i < 784; i++) {
          const v = Math.round(input[i] * 255);
          img.data[i * 4] = v;
          img.data[i * 4 + 1] = v;
          img.data[i * 4 + 2] = v;
          img.data[i * 4 + 3] = 255;
        }
        pctx.putImageData(img, 0, 0);
      }
    };

    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [model]);

  const label =
    pantsProbability === null
      ? 'Waiting'
      : pantsProbability >= 0.5
        ? 'Pants'
        : 'Shirt';

  const confidence =
    pantsProbability === null
      ? 0
      : Math.max(pantsProbability, 1 - pantsProbability);

  return (
    <main>
      <h1>Shirt or Pants</h1>

      <div className="cameraWrap">
        <video ref={videoRef} autoPlay playsInline muted />
        <canvas ref={outlineRef} width={SIZE} height={SIZE} className="outline" />
        <div className="guide" />
      </div>

      <canvas ref={canvasRef} width={SIZE} height={SIZE} hidden />

      <button onClick={startCamera} disabled={!model}>
        Start camera
      </button>

      <section className="result">
        <strong>{label}</strong>
        <span>
          {pantsProbability === null
            ? message
            : `${Math.round(confidence * 100)}% confidence`}
        </span>
        <div className="bar">
          <div style={{ width: `${confidence * 100}%` }} />
        </div>
      </section>

      <canvas ref={previewRef} width={28} height={28} className="preview" />
    </main>
  );
}