package org.com.example.neural;

import java.io.IOException;
import java.util.*;

public class Controller {

    // O dataset XOR
    double[][][] XOR = new double[][][]{
            {{0, 0}, {0}},
            {{0, 1}, {1}},
            {{1, 0}, {1}},
            {{1, 1}, {0}}
    };

    public static void main(String[] args) {
        Controller controller = new Controller();
        Scanner scanner = new Scanner(System.in);
        int option = -1;

        do {
            System.out.println("\n===== MENU PRINCIPAL =====");
            System.out.println("1. Executar Perceptron Simples (com CMC)");
            System.out.println("2. Executar Perceptron MLP");
            System.out.println("0. Sair");
            System.out.print("Escolha uma opção: ");

            try {
                option = scanner.nextInt();

                switch (option) {
                    case 1:
                        controller.ExecutarPerceptronSimples();
                        break;
                    case 2:
                        controller.menuMLP(scanner);
                        break;
                    case 0:
                        System.out.println("Saindo...");
                        break;
                    default:
                        System.out.println("Opção inválida! Tente novamente.");
                        break;
                }
            } catch (InputMismatchException e) {
                System.out.println("Entrada inválida. Por favor, digite um número.");
                scanner.next();
                option = -1;
            }

        } while (option != 0);

        scanner.close();
        System.out.println("Programa encerrado.");
    }

    private void menuMLP(Scanner scanner) {
        int option = -1;
        do {
            System.out.println("\n--- MLP: Escolha o Dataset ---");
            System.out.println("1. Abalone");
            System.out.println("2. CMC (Contraceptive Method Choice)");
            System.out.println("3. XOR");
            System.out.println("0. Voltar ao Menu Principal");
            System.out.print("Escolha uma opção: ");

            try {
                option = scanner.nextInt();
                switch (option) {
                    case 1:
                        ExecutarPerceptronMLP("ABALONE");
                        break;
                    case 2:
                        ExecutarPerceptronMLP("CMC");
                        break;
                    case 3:
                        ExecutarPerceptronMLP("XOR");
                        break;
                    case 0:
                        System.out.println("Voltando...");
                        break;
                    default:
                        System.out.println("Opção inválida!");
                        break;
                }
            } catch (InputMismatchException e) {
                System.out.println("Entrada inválida. Digite um número.");
                scanner.next();
                option = -1;
            }
        } while (option != 0);
    }

    private void ExecutarPerceptronMLP(String datasetChoice) {
        try {
            List<double[][]> allData;
            int numInputs, numOutputs, numHidden;
            long epocas = 10000;

            switch (datasetChoice) {
                case "ABALONE":
                    System.out.println("\n--- Executando MLP com dataset Abalone ---");
                    allData = LeitorCSV.lerAbalone("abalone.data");
                    Normalizador.normalizar(allData); // normaliza os dados
                    numInputs = 10;
                    numOutputs = 3;
                    numHidden = 15;
                    break;

                case "CMC":
                    System.out.println("\n--- Executando MLP com dataset CMC ---");
                    allData = LeitorCSV.ler("cmc.data");
                    Normalizador.normalizar(allData); // normaliza os dados
                    numInputs = 9;
                    numOutputs = 3;
                    numHidden = 6;
                    break;

                case "XOR":
                    System.out.println("\n--- Executando MLP com dataset XOR ---");
                    allData = new ArrayList<>(Arrays.asList(XOR));
                    // XOR já ta no intervalo [0, 1]
                    numInputs = 2;
                    numOutputs = 1;
                    numHidden = 3;
                    break;

                default:
                    System.out.println("Dataset desconhecido.");
                    return;
            }

            Map<List<Double>, List<double[][]>> samplesByClass = new HashMap<>();
            for (double[][] sample : allData) {
                // na XOR, a saída é um único valor
                List<Double> key = new ArrayList<>();
                for (double val : sample[1]) {
                    key.add(val);
                }
                samplesByClass.computeIfAbsent(key, k -> new ArrayList<>()).add(sample);
            }

            List<double[][]> baseTreino = new ArrayList<>();
            List<double[][]> baseTeste = new ArrayList<>();
            double trainingSplitRatio = 0.75;

            for (List<double[][]> classSamples : samplesByClass.values()) {
                Collections.shuffle(classSamples);
                int splitPoint = (int) (classSamples.size() * trainingSplitRatio);
                baseTreino.addAll(classSamples.subList(0, splitPoint));
                baseTeste.addAll(classSamples.subList(splitPoint, classSamples.size()));
            }

            if (baseTeste.isEmpty() && !baseTreino.isEmpty()) {
                baseTeste.add(baseTreino.remove(baseTreino.size() - 1));
            }

            MLP mlp = new MLP(numInputs, numHidden, numOutputs);
            mlp.run(baseTreino, baseTeste, epocas);

        } catch (IOException e) {
            System.err.println("Erro de arquivo: Verifique se o arquivo '" + e.getMessage() + "' está na pasta correta.");
        } catch (Exception e) {
            System.err.println("Erro ao executar o Perceptron MLP: " + e.getMessage());
            e.printStackTrace();
        }
    }

    private void ExecutarPerceptronSimples() {
        try {
            System.out.println("\n--- Executando Perceptron Simples ---");

            List<double[][]> lista_de_dados = LeitorCSV.ler("cmc.data");

            SimplePerceptron perceptron = new SimplePerceptron(9 , 3);

            int epocas = 10000;
            for (int epoca = 0; epoca < epocas; epoca++) {
                double erro_aprox = 0.0;
                int erro_class = 0;

                for (double[][] data : lista_de_dados) {
                    double[] inputs = data[0];
                    double[] targets = data[1];
                    double[] outputs = perceptron.train(inputs, targets);

                    for (int k = 0; k < outputs.length; k++) {
                        erro_aprox += Math.abs(outputs[k] - targets[k]);
                    }

                    double[] saidas_disparadas = new double[outputs.length];
                    for(int k=0; k < outputs.length; k++) {
                        if (outputs[k] >= 0.5) {
                            saidas_disparadas[k] = 1.0;
                        } else {
                            saidas_disparadas[k] = 0.0;
                        }
                    }

                    int erro_amostra = 0;
                    for(int k=0; k < targets.length; k++) {
                        if (saidas_disparadas[k] != targets[k]) {
                            erro_amostra = 1;
                            break;
                        }
                    }
                    erro_class += erro_amostra;
                }

                double taxa_de_erro = (double) erro_class/lista_de_dados.size();
                System.out.printf("Época %d - Erro de aproximação: %.4f - Erro de classificação: %.4f%n",(epoca + 1), erro_aprox, taxa_de_erro);
                //System.out.println("____________________________"); // Comentado para uma saída mais limpa
            }

        } catch (Exception e) {
            System.err.println("Erro ao executar o Perceptron Simples: " + e.getMessage());
            e.printStackTrace();
        }
    }
}