package org.com.example.neural;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Random;

public class MLP {
    private final int qtdIn, qtdH, qtdOut;
    private final double[][] WH, WO;
    private final double mi = 0.3;

    public MLP(int qtdIn, int qtdH, int qtdOut) {
        this.qtdIn = qtdIn;
        this.qtdH = qtdH;
        this.qtdOut = qtdOut;

        this.WH = new double[qtdIn + 1][qtdH];
        this.WO = new double[qtdH + 1][qtdOut];
        inicializaPesos();
    }

    private void inicializaPesos() {
        Random rand = new Random();
        double range = 0.03;

        for (int i = 0; i < WH.length; i++) {
            for (int j = 0; j < WH[0].length; j++) {
                WH[i][j] = (rand.nextDouble() * 2 * range) - range;
            }
        }
        for (int i = 0; i < WO.length; i++) {
            for (int j = 0; j < WO[0].length; j++) {
                WO[i][j] = (rand.nextDouble() * 2 * range) - range;
            }
        }
    }

    private double sigmoide(double u) {
        return 1.0 / (1.0 + Math.exp(-u));
    }

    private double derivadaSigmoide(double saida) {
        return saida * (1.0 - saida);
    }

    public double[] treinar(double[] X, double[] Y) {

        double[] x = Arrays.copyOf(X, qtdIn + 1);
        x[qtdIn] = 1.0;

        double[] H = new double[qtdH + 1];
        for (int j = 0; j < qtdH; j++) {
            double u = 0;
            for (int i = 0; i < x.length; i++) {
                u += x[i] * WH[i][j];
            }
            H[j] = sigmoide(u);
        }
        H[qtdH] = 1.0;

        double[] out = new double[qtdOut];
        for (int j = 0; j < qtdOut; j++) {
            double u = 0;
            for (int i = 0; i < H.length; i++) {
                u += H[i] * WO[i][j];
            }
            out[j] = sigmoide(u);
        }

        // --- Backpropagation ---
        double[] deltaO = new double[qtdOut];
        for (int j = 0; j < qtdOut; j++) {
            deltaO[j] = (Y[j] - out[j]) * derivadaSigmoide(out[j]);
        }

        double[] deltaH = new double[qtdH];
        for (int h = 0; h < qtdH; h++) {
            double soma = 0;
            for (int j = 0; j < qtdOut; j++) {
                soma += deltaO[j] * WO[h][j];
            }
            deltaH[h] = soma * derivadaSigmoide(H[h]);
        }

        for (int j = 0; j < qtdOut; j++) {
            for (int i = 0; i < H.length; i++) {
                WO[i][j] += mi * deltaO[j] * H[i];
            }
        }

        for (int j = 0; j < qtdH; j++) {
            for (int i = 0; i < x.length; i++) {
                WH[i][j] += mi * deltaH[j] * x[i];
            }
        }

        return out;
    }

    public double[] teste(double[] X) {
        // 1. X recebe Xin + 1 (Adiciona o bias)
        double[] x = Arrays.copyOf(X, qtdIn + 1);
        x[qtdIn] = 1.0;

        // 2. CALCULA H
        double[] H = new double[qtdH + 1];
        for (int j = 0; j < qtdH; j++) {
            double u = 0;
            for (int i = 0; i < x.length; i++) {
                u += x[i] * WH[i][j];
            }
            H[j] = sigmoide(u);
        }
        H[qtdH] = 1.0; // Bias para a camada de saída

        // 3. CALCULA O (Saída, representada por Theta no quadro)
        double[] out = new double[qtdOut];
        for (int j = 0; j < qtdOut; j++) {
            double u = 0;
            for (int i = 0; i < H.length; i++) {
                u += H[i] * WO[i][j];
            }
            out[j] = sigmoide(u);
        }

        // 4. RETORNA O
        return out;
    }

    private double threshold(double out) {
        return (out >= 0.5) ? 1.0 : 0.0;
    }

    public void run(List<double[][]> baseTreino, List<double[][]> baseTeste, long epocas) {
        System.out.println("Iniciando Treinamento e Teste...");
        System.out.printf("Tamanho da Base de Treino: %d amostras%n", baseTreino.size());
        System.out.printf("Tamanho da Base de Teste: %d amostras%n%n", baseTeste.size());

        for (int epoca = 1; epoca <= epocas; epoca++) {
            Collections.shuffle(baseTreino);

            double erroAproxTreino = 0.0;
            int erroClassTreino = 0;

            for (double[][] amostra : baseTreino) {
                double[] x = amostra[0];
                double[] y = amostra[1];
                double[] output = this.treinar(x, y);

                for (int i = 0; i < output.length; i++) {
                    erroAproxTreino += 0.5 * Math.pow(y[i] - output[i], 2);
                }

                // erro de classificação com Limiar Dinâmico
                double[] saidaClassificada = aplicarLimiarDinamico(output);
                double[] alvoOriginal = aplicarLimiarDinamico(y);
                if (!Arrays.equals(saidaClassificada, alvoOriginal)) {
                    erroClassTreino++;
                }
            }

            double erroAproxTeste = 0.0;
            int erroClassTeste = 0;

            for (double[][] amostra : baseTeste) {
                double[] x = amostra[0];
                double[] y = amostra[1];
                double[] output = this.teste(x);

                for (int i = 0; i < output.length; i++) {
                    erroAproxTeste += 0.5 * Math.pow(y[i] - output[i], 2);
                }

                double[] saidaClassificada = aplicarLimiarDinamico(output);
                double[] alvoOriginal = aplicarLimiarDinamico(y);
                if (!Arrays.equals(saidaClassificada, alvoOriginal)) {
                    erroClassTeste++;
                }
            }

            System.out.printf("Epc %d |Erro de Apox Treino: %.4f| Erro de Classificação Treino: %d| Erro de Apox teste: %.4f| Erro de Classificação Teste: %d\n",
                    epoca, erroAproxTreino, erroClassTreino, erroAproxTeste, erroClassTeste);
        }
    }

    //Encontra o índice do neurônio com a maior ativação.
    private double[] aplicarLimiarDinamico(double[] output) {
        double[] resultado = new double[output.length];
        int indiceMaior = 0;
        for (int i = 1; i < output.length; i++) {
            if (output[i] > output[indiceMaior]) {
                indiceMaior = i;
            }
        }
        resultado[indiceMaior] = 1.0;
        return resultado;
    }



}