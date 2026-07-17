package com.largemodel.largemodellanguage;


import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.util.ModelSerializer;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.io.*;
import java.util.*;

public class MechanicLSTMGenerator {

    static MultiLayerNetwork model;
    static Map<String, Integer> vocab = new HashMap<>();
    static List<String> words = new ArrayList<>();

    static {
        try {
            model = ModelSerializer.restoreMultiLayerNetwork(
                    new File("mechanic-lstm.zip"));

            ObjectInputStream ois =
                    new ObjectInputStream(new FileInputStream("lstm-vocab.ser"));

            vocab = (Map<String, Integer>) ois.readObject();
            words = new ArrayList<>(vocab.keySet());
            ois.close();

        } catch (Exception e) {
            e.printStackTrace();
        }
    }

    static INDArray textToVector(String text) {

        INDArray v = Nd4j.zeros(1, vocab.size());

        for (String word : text.split(" ")) {
            if (vocab.containsKey(word)) {
                v.putScalar(0, vocab.get(word), 1);
            }
        }
        return v;
    }

    public static String generate(String start, int length) {

        StringBuilder result = new StringBuilder(start);
        String current = start;

        for (int i = 0; i < length; i++) {

            INDArray output = model.output(textToVector(current));
            int index = output.argMax(1).getInt(0);

            String next = words.get(index);

            result.append(" ").append(next);

            String[] parts = result.toString().split(" ");
            current = parts[parts.length-2] + " " + parts[parts.length-1];
        }

        return result.toString();
    }
}