package org.com.example.neural;

import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

public class LeitorCSV {

    public static List<double[][]> ler(String path){
        List<double[][]> dados = new ArrayList<>();

        try(BufferedReader buffer = new BufferedReader(new FileReader(path))){
            String line;

            //enquanto a primeira n for nula
            while ((line = buffer.readLine()) != null){

                //tira os espaços
                line = line.trim();

                //se a linha ta vazia continua pra prox
                if(line.isEmpty()){
                    continue;
                }

                //separa pela ,
                String[] partes = line.split(",");

                //tranforma a ultima coluna em valores numericos
                int classes = Integer.parseInt(partes[partes.length-1]);

                //entradas, tranforma tudo em valores numericos
                double[] entradas = new double[partes.length-1];
                for (int i=0; i< partes.length-1; i++){
                    entradas[i] = Double.parseDouble(partes[i]);
                }

                //saidas, transforma as classes(1 2 e 3) em um vetor de 3 posições
                double[] target = new double[3];
                target[classes-1] = 1.0;

                //add no dataset, teremos uma lista com 12 colunas(9 de entradas e 3 de classes)
                dados.add(new double[][]{entradas, target});

            }
        }catch (Exception e){
            e.printStackTrace();
        }

        return dados;
    }

    public static List<double[][]> lerAbalone(String caminho) throws IOException {
        List<double[][]> dados = new ArrayList<>();
        String linha;

        try (BufferedReader br = new BufferedReader(new FileReader(caminho))) {
            while ((linha = br.readLine()) != null) {
                String[] valores = linha.split(",");

                // one hot encoding
                double[] entradas = new double[10];
                switch (valores[0]) {
                    case "M":
                        entradas[0] = 1.0;
                        entradas[1] = 0.0;
                        entradas[2] = 0.0;
                        break;
                    case "F":
                        entradas[0] = 0.0;
                        entradas[1] = 1.0;
                        entradas[2] = 0.0;
                        break;
                    case "I":
                        entradas[0] = 0.0;
                        entradas[1] = 0.0;
                        entradas[2] = 1.0;
                        break;
                }

                for (int i = 1; i < 8; i++) {
                    entradas[i + 2] = Double.parseDouble(valores[i]);
                }

                // one hot encoding
                double[] saidas = new double[3];
                int rings = Integer.parseInt(valores[8]);

                if (rings <= 8) {//criança
                    saidas[0] = 1.0;
                    saidas[1] = 0.0;
                    saidas[2] = 0.0;
                } else if (rings <= 11) {//adulto
                    saidas[0] = 0.0;
                    saidas[1] = 1.0;
                    saidas[2] = 0.0;
                } else {//idoso
                    saidas[0] = 0.0;
                    saidas[1] = 0.0;
                    saidas[2] = 1.0;
                }

                // desloca a Saída
                double[] saidasDeslocadas = deslocarSaida(saidas);

                dados.add(new double[][]{entradas, saidasDeslocadas});
            }
        }
        return dados;
    }

    // saída muda de [1, 0] para [0.995, 0.005].
    private static double[] deslocarSaida(double[] saidaOriginal) {
        double[] novaSaida = new double[saidaOriginal.length];
        double min = 0.005;
        double max = 1.0 - (min * (saidaOriginal.length - 1));

        for (int i = 0; i < saidaOriginal.length; i++) {
            if (saidaOriginal[i] == 1.0) {
                novaSaida[i] = max;
            } else {
                novaSaida[i] = min;
            }
        }
        return novaSaida;
    }
}
