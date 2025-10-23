class SimpleNN {
  constructor(...layers) {
    this.layers = layers; // e.g. 3, 4, 2
    this.weights = [];
    this.biases = [];
    this.lr = 0.1;

    // Initialize weights and biases randomly
    for (let i = 0; i < layers.length - 1; i++) {
      const inputSize = layers[i];
      const outputSize = layers[i + 1];
      let layerWeights = [];
      let layerBiases = [];
      for (let o = 0; o < outputSize; o++) {
        let neuronWeights = [];
        for (let j = 0; j < inputSize; j++) {
          neuronWeights.push(Math.random() * 2 - 1);
        }
        layerWeights.push(neuronWeights);
        layerBiases.push(Math.random() * 2 - 1);
      }
      this.weights.push(layerWeights);
      this.biases.push(layerBiases);
    }
  }

  // Sigmoid activation
  sigmoid(x) {
    return 1 / (1 + Math.exp(-x));
  }

  sigmoidDerivative(x) {
    const s = this.sigmoid(x);
    return s * (1 - s);
  }

  // Forward pass
  forward(inputs) {
    let activations = [inputs];
    let totals = [];

    for (let l = 0; l < this.weights.length; l++) {
      let layerTotals = [];
      let layerActivations = [];
      for (let i = 0; i < this.weights[l].length; i++) {
        let sum = this.biases[l][i];
        for (let j = 0; j < this.weights[l][i].length; j++) {
          sum += this.weights[l][i][j] * activations[l][j];
        }
        layerTotals.push(sum);
        layerActivations.push(this.sigmoid(sum));
      }
      totals.push(layerTotals);
      activations.push(layerActivations);
    }

    return { activations, totals };
  }

  // Backpropagation
  backward(inputs, targets) {
    const { activations, totals } = this.forward(inputs);
    const L = this.layers.length - 1;
    let errors = [];

    // Output layer error
    errors[L - 1] = [];
    for (let i = 0; i < activations[L].length; i++) {
      errors[L - 1][i] = (activations[L][i] - targets[i]) * this.sigmoidDerivative(totals[L - 1][i]);
    }

    // Hidden layers error
    for (let l = L - 2; l >= 0; l--) {
      errors[l] = [];
      for (let i = 0; i < this.layers[l + 1]; i++) {
        let errorSum = 0;
        for (let k = 0; k < this.layers[l + 2]; k++) {
          errorSum += this.weights[l + 1][k][i] * errors[l + 1][k];
        }
        errors[l][i] = errorSum * this.sigmoidDerivative(totals[l][i]);
      }
    }

    // Update weights and biases
    for (let l = 0; l < this.weights.length; l++) {
      for (let i = 0; i < this.weights[l].length; i++) {
        for (let j = 0; j < this.weights[l][i].length; j++) {
          this.weights[l][i][j] -= this.lr * errors[l][i] * activations[l][j];
        }
        this.biases[l][i] -= this.lr * errors[l][i];
      }
    }
  }

  train(inputs, targets, epochs = 1000) {
    for (let e = 0; e < epochs; e++) {
      this.backward(inputs, targets);
      if (e % Math.floor(epochs / 10) === 0) {
        console.log(`Epoch ${e}:`, this.predict(inputs).map(x => +x.toFixed(3)));
      }
    }
  }

  predict(inputs) {
    return this.forward(inputs).activations.at(-1);
  }
}
