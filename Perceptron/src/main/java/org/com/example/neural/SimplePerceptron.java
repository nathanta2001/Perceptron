package org.com.example.neural;

import java.util.Arrays;

public class SimplePerceptron {
    private double[][] weights;
    private int inputCount, outputCount;
    private double learningRate;

    public SimplePerceptron(int inputCount, int outputCount) {
        this.learningRate = 0.01;
        this.inputCount = inputCount;
        this.outputCount = outputCount;

        weights = new double[inputCount + 1][outputCount];
        for (int i = 0; i < weights.length; i++) {
            Arrays.fill(weights[i], -0.3);
        }
    }

    public double[] train(double[] inputs, double[] targets) {
        double[] extendedInputs = new double[inputs.length + 1];
        System.arraycopy(inputs, 0, extendedInputs, 0, inputs.length);
        extendedInputs[inputs.length] = 1;

        double[] outputs = new double[outputCount];
        for (int j = 0; j < outputs.length; j++) {
            double activation = 0.0;
            for (int i = 0; i < extendedInputs.length; i++) {
                activation += weights[i][j] * extendedInputs[i];
            }
            outputs[j] = 1 / (1 + Math.exp(-activation));
        }

        for (int j = 0; j < outputCount; j++) {
            for (int i = 0; i < extendedInputs.length; i++) {
                weights[i][j] += learningRate * (targets[j] - outputs[j]) * extendedInputs[i];
            }
        }

        return outputs;
    }
}
