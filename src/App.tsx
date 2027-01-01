import { useEffect, useRef, useState } from 'react';
import { predictPants, type BinaryModel } from './model/binaryModel';
import './styles.css';

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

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

      ctx.drawImage(video, sx, sy, side, side, 0, 0, 28, 28);

      const rgba = ctx.getImageData(0, 0, 28, 28).data;
      const grey = new Float32Array(784);

      for (let i = 0; i < 784; i++) {
        grey[i] =
          (0.299 * rgba[i * 4] +
            0.587 * rgba[i * 4 + 1] +
            0.114 * rgba[i * 4 + 2]) / 255;
      }

      // Fashion-MNIST is light item on dark background.
      // Invert bright-background scans to match it.
      let border = 0;
      let borderCount = 0;

      for (let i = 0; i < 28; i++) {
        border +=
          grey[i] +
          grey[27 * 28 + i] +
          grey[i * 28] +
          grey[i * 28 + 27];
        borderCount += 4;
      }

      if (border / borderCount > 0.5) {
        for (let i = 0; i < 784; i++) {
          grey[i] = 1 - grey[i];
        }
      }

      setPantsProbability(predictPants(model, grey));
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
        <div className="guide" />
      </div>

      <canvas ref={canvasRef} width={28} height={28} hidden />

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
    </main>
  );
}