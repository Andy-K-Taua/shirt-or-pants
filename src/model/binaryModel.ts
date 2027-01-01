export type BinaryModel = {
  weights: number[];
  bias: number;
};

export function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-z));
}

/** Returns probability of pants. Shirt probability is 1 - this. */
export function predictPants(
  model: BinaryModel,
  pixels: ArrayLike<number>
): number {
  let z = model.bias;

  for (let i = 0; i < model.weights.length; i++) {
    z += pixels[i] * model.weights[i];
  }

  return sigmoid(z);
}