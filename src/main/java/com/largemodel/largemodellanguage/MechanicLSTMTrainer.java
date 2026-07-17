package com.largemodel.largemodellanguage;


import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.nn.conf.MultiLayerConfiguration;
import org.deeplearning4j.nn.conf.NeuralNetConfiguration;
import org.deeplearning4j.nn.conf.layers.*;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.lossfunctions.LossFunctions;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.dataset.DataSet;
import org.deeplearning4j.util.ModelSerializer;

import java.io.*;
import java.util.*;

public class MechanicLSTMTrainer {

    static Map<String, Integer> vocab = new HashMap<>();
    static List<String> words = new ArrayList<>();

    public static void main(String[] args) throws Exception {

        List<String[]> sequences = new ArrayList<>();

        BufferedReader reader = new BufferedReader(
                new InputStreamReader(
                        MechanicLSTMTrainer.class.getClassLoader()
                                .getResourceAsStream("mechanic_llm.txt")
                )
        );

        String line;

        
        while ((line = reader.readLine()) != null) {

            String[] tokens = line.toLowerCase().split(" ");

            for (int i = 0; i < tokens.length - 4; i++) {
                sequences.add(new String[]{
                        tokens[i] + " " + tokens[i+1],
                        tokens[i+2]
                });
            }
        }

        buildVocab(sequences);

        int vocabSize = vocab.size();

       MultiLayerConfiguration config =
    new NeuralNetConfiguration.Builder()
        .updater(new Adam(0.0005))  
        .list()

        
        .layer(new EmbeddingSequenceLayer.Builder()
                .nIn(vocabSize)
                .nOut(128)   
                .build())

       
        .layer(new LSTM.Builder()
                .nIn(128)
                .nOut(256)  
                .activation(Activation.TANH)
                .build())

        
        .layer(new RnnOutputLayer.Builder(
                LossFunctions.LossFunction.MCXENT)
                .activation(Activation.SOFTMAX)
                .nIn(256)
                .nOut(vocabSize)
                .build())

        .build();
        MultiLayerNetwork model = new MultiLayerNetwork(config);
        model.init();


for (int epoch = 0; epoch < 1000; epoch++) {
    Collections.shuffle(sequences);

    for (String[] pair : sequences) {

      INDArray input = textToVector(pair[0]);

        int timeSteps = pair[0].split(" ").length;

       
        INDArray output = Nd4j.zeros(1, vocabSize);

        
       output.putScalar(0, vocab.get(pair[1]), 1);

        model.fit(new DataSet(input, output));
    }

    System.out.println("Epoch " + epoch + " done");
}
        ModelSerializer.writeModel(model,
                new File("mechanic-lstm.zip"), true);

        ObjectOutputStream oos =
                new ObjectOutputStream(
                        new FileOutputStream("lstm-vocab.ser"));

        oos.writeObject(vocab);
        oos.close();

        System.out.println("LSTM Model Trained!");
    }

    static void buildVocab(List<String[]> sequences) {

        int index = 0;

        for (String[] pair : sequences) {

            for (String word : pair[0].split(" ")) {
                if (!vocab.containsKey(word)) {
                    vocab.put(word, index++);
                    words.add(word);
                }
            }

            if (!vocab.containsKey(pair[1])) {
                vocab.put(pair[1], index++);
                words.add(pair[1]);
            }
        }
    }

   static INDArray textToVector(String text) {

    String[] tokens = text.split(" ");
    int timeSteps = tokens.length;

   
    INDArray input = Nd4j.zeros(1, 1, timeSteps);

    for (int t = 0; t < tokens.length; t++) {
        if (vocab.containsKey(tokens[t])) {
            input.putScalar(new int[]{0, 0, t}, vocab.get(tokens[t]));
        }
    }

    return input;
}
}