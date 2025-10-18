package org.com.example.neural;

import java.util.List;

public class Normalizador {

    //Normaliza as entradas para o intervalo [0, 1].
    public static void normalizar(List<double[][]> dados) {
        if (dados == null || dados.isEmpty()) {
            return;
        }

        int num = dados.get(0)[0].length;
        double[] min = new double[num];
        double[] max = new double[num];

        for (int i = 0; i < num; i++) {
            min[i] = Double.MAX_VALUE;
            max[i] = Double.MIN_VALUE;
        }

        for (double[][] amostra : dados) {
            for (int i = 0; i < num; i++) {
                if (amostra[0][i] < min[i]) {
                    min[i] = amostra[0][i];
                }
                if (amostra[0][i] > max[i]) {
                    max[i] = amostra[0][i];
                }
            }
        }

        // fórmula de normalização
        for (double[][] amostra : dados) {
            for (int i = 0; i < num; i++) {
                double range = max[i] - min[i];
                if (range == 0) { // Evita dividir por 0
                    amostra[0][i] = 0;
                } else {
                    amostra[0][i] = (amostra[0][i] - min[i]) / range;
                }
            }
        }
    }
}