// Tiny neural net: 1024 -> 16 ReLU -> 10 softmax, cross-entropy loss, plain SGD.
// All weights stored as flat Float32Arrays for speed.

function randn() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

class NeuralNet {
  constructor(inputSize = 1024, hiddenSize = 16, outputSize = 10) {
    this.inputSize = inputSize;
    this.hiddenSize = hiddenSize;
    this.outputSize = outputSize;
    this.reset();
  }

  reset() {
    const w1scale = Math.sqrt(2 / this.inputSize);
    const w2scale = Math.sqrt(2 / this.hiddenSize);
    this.W1 = new Float32Array(this.hiddenSize * this.inputSize);
    this.b1 = new Float32Array(this.hiddenSize);
    this.W2 = new Float32Array(this.outputSize * this.hiddenSize);
    this.b2 = new Float32Array(this.outputSize);
    for (let i = 0; i < this.W1.length; i++) this.W1[i] = randn() * w1scale;
    for (let i = 0; i < this.W2.length; i++) this.W2[i] = randn() * w2scale;

    this.input = new Float32Array(this.inputSize);
    this.z1 = new Float32Array(this.hiddenSize);
    this.h = new Float32Array(this.hiddenSize);
    this.z2 = new Float32Array(this.outputSize);
    this.out = new Float32Array(this.outputSize);

    this.dW1 = new Float32Array(this.W1.length);
    this.db1 = new Float32Array(this.b1.length);
    this.dW2 = new Float32Array(this.W2.length);
    this.db2 = new Float32Array(this.b2.length);

    // Magnitude of most-recent applied update, used to pulse weights in the viz.
    this.dW1_last = new Float32Array(this.W1.length);
    this.dW2_last = new Float32Array(this.W2.length);
  }

  forward(input) {
    this.input = input;
    const { inputSize, hiddenSize, outputSize } = this;

    for (let j = 0; j < hiddenSize; j++) {
      let s = this.b1[j];
      const row = j * inputSize;
      for (let i = 0; i < inputSize; i++) s += this.W1[row + i] * input[i];
      this.z1[j] = s;
      this.h[j] = s > 0 ? s : 0;
    }

    for (let k = 0; k < outputSize; k++) {
      let s = this.b2[k];
      const row = k * hiddenSize;
      for (let j = 0; j < hiddenSize; j++) s += this.W2[row + j] * this.h[j];
      this.z2[k] = s;
    }

    let maxZ = -Infinity;
    for (let k = 0; k < outputSize; k++) if (this.z2[k] > maxZ) maxZ = this.z2[k];
    let sumExp = 0;
    for (let k = 0; k < outputSize; k++) {
      this.out[k] = Math.exp(this.z2[k] - maxZ);
      sumExp += this.out[k];
    }
    for (let k = 0; k < outputSize; k++) this.out[k] /= sumExp;
    return this.out;
  }

  // Accumulates gradients from the current forward pass given a one-hot target.
  backward(target) {
    const { inputSize, hiddenSize, outputSize } = this;
    const dz2 = new Float32Array(outputSize);
    for (let k = 0; k < outputSize; k++) dz2[k] = this.out[k] - target[k];

    for (let k = 0; k < outputSize; k++) {
      this.db2[k] += dz2[k];
      const row = k * hiddenSize;
      for (let j = 0; j < hiddenSize; j++) this.dW2[row + j] += dz2[k] * this.h[j];
    }

    const dh = new Float32Array(hiddenSize);
    for (let j = 0; j < hiddenSize; j++) {
      let s = 0;
      for (let k = 0; k < outputSize; k++) s += this.W2[k * hiddenSize + j] * dz2[k];
      dh[j] = s;
    }

    const dz1 = new Float32Array(hiddenSize);
    for (let j = 0; j < hiddenSize; j++) dz1[j] = this.z1[j] > 0 ? dh[j] : 0;

    for (let j = 0; j < hiddenSize; j++) {
      this.db1[j] += dz1[j];
      const row = j * inputSize;
      for (let i = 0; i < inputSize; i++) this.dW1[row + i] += dz1[j] * this.input[i];
    }
  }

  zeroGrad() {
    this.dW1.fill(0); this.db1.fill(0);
    this.dW2.fill(0); this.db2.fill(0);
  }

  applyGrad(lr, batchSize) {
    const scale = lr / batchSize;
    for (let i = 0; i < this.dW1.length; i++) {
      const g = this.dW1[i] * scale;
      this.dW1_last[i] = g;
      this.W1[i] -= g;
    }
    for (let i = 0; i < this.db1.length; i++) this.b1[i] -= this.db1[i] * scale;
    for (let i = 0; i < this.dW2.length; i++) {
      const g = this.dW2[i] * scale;
      this.dW2_last[i] = g;
      this.W2[i] -= g;
    }
    for (let i = 0; i < this.db2.length; i++) this.b2[i] -= this.db2[i] * scale;
  }

  // One full-batch SGD step over the dataset. Returns mean loss.
  trainStep(dataset, lr) {
    if (dataset.length === 0) return null;
    this.zeroGrad();
    let totalLoss = 0;
    const target = new Float32Array(this.outputSize);
    for (const ex of dataset) {
      this.forward(ex.input);
      target.fill(0);
      target[ex.label] = 1;
      totalLoss += -Math.log(Math.max(this.out[ex.label], 1e-12));
      this.backward(target);
    }
    this.applyGrad(lr, dataset.length);
    return totalLoss / dataset.length;
  }
}
