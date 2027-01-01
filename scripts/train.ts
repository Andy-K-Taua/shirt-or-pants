import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { predictPants, type BinaryModel } from '../src/model/binaryModel';

type Example = {
  pixels: Float32Array;
  label: 0 | 1; // 0 = shirt, 1 = pants
};

function readImages(path: string): Uint8Array[] {
  const data = gunzipSync(readFileSync(path));
  const count = data.readUInt32BE(4);
  const rows = data.readUInt32BE(8);
  const cols = data.readUInt32BE(12);
  const size = rows * cols;

  return Array.from({ length: count }, (_, i) =>
    data.subarray(16 + i * size, 16 + (i + 1) * size)
  );
}

function readLabels(path: string): Uint8Array {
  const data = gunzipSync(readFileSync(path));
  return data.subarray(8);
}

function load(split: 'train' | 't10k'): Example[] {
  const images = readImages(`data/raw/${split}-images-idx3-ubyte.gz`);
  const labels = readLabels(`data/raw/${split}-labels-idx1-ubyte.gz`);
  const examples: Example[] = [];

  for (let i = 0; i < labels.length; i++) {
    // Fashion-MNIST: 0 = T-shirt/top, 1 = Trouser
    if (labels[i] !== 0 && labels[i] !== 1) continue;

    examples.push({
      pixels: Float32Array.from(images[i], (v) => v / 255),
      label: labels[i] as 0 | 1,
    });
  }

  return examples;
}

function accuracy(model: BinaryModel, examples: Example[]): number {
  let correct = 0;

  for (const ex of examples) {
    const predicted = predictPants(model, ex.pixels) >= 0.5 ? 1 : 0;
    if (predicted === ex.label) correct++;
  }

  return correct / examples.length;
}

const train = load('train');
const test = load('t10k');

const model: BinaryModel = {
  weights: new Array(784).fill(0),
  bias: 0,
};

const epochs = 12;

console.log(`Training examples: ${train.length}`);
console.log(`Test examples: ${test.length}`);

for (let epoch = 1; epoch <= epochs; epoch++) {
  // Deterministic shuffle
  let seed = epoch * 1234567;
  const random = () =>
    (seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296;

  for (let i = train.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [train[i], train[j]] = [train[j], train[i]];
  }

  const learningRate = 0.2 / Math.sqrt(epoch);
  let loss = 0;

  for (const ex of train) {
    const p = predictPants(model, ex.pixels);
    const error = p - ex.label;

    loss += -(
      ex.label * Math.log(p + 1e-9) +
      (1 - ex.label) * Math.log(1 - p + 1e-9)
    );

    for (let i = 0; i < 784; i++) {
      model.weights[i] -= learningRate * error * ex.pixels[i];
    }

    model.bias -= learningRate * error;
  }

  console.log(
    `Epoch ${epoch}: loss ${(loss / train.length).toFixed(4)} ` +
    `train ${(accuracy(model, train) * 100).toFixed(2)}% ` +
    `test ${(accuracy(model, test) * 100).toFixed(2)}%`
  );
}

mkdirSync('public/model', { recursive: true });
writeFileSync('public/model/weights.json', JSON.stringify(model));

console.log('Saved public/model/weights.json');