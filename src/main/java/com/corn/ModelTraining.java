package com.corn;

import java.io.*;
import java.nio.file.*;
import java.util.*;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.evaluation.classification.Evaluation;

public class ModelTraining {

    static final int EPOCHS = 5;
    static final int BATCH_SIZE = 8;

    static INDArray loadImage(File file) throws IOException {
        return Nd4j.create(Main.preprocessImage(file))
            .permute(2, 0, 1)
            .dup()
            .reshape(1, 3, 224, 224);
    }

    static List<File> getImages(File directory) {
        List<File> images = new ArrayList<>();

        File[] files = directory.listFiles();

        if (files != null) {
            for (File file : files) {
                if (file.isFile() &&
                    file.getName().toLowerCase()
                    .matches(".*\\.(jpg|jpeg|png)$")) {
                    images.add(file);
                }
            }
        }

        return images;
    }

    public static void main(String[] args) throws Exception {

        File trainDir = new File("corn_dataset/train");
        File valDir = new File("corn_dataset/val");

        if (!trainDir.isDirectory() || !valDir.isDirectory()) {
            System.out.println("Prepare the dataset first.");
            return;
        }

        String[] classes = trainDir.list(
            (dir, name) -> new File(dir, name).isDirectory()
        );

        if (classes == null || classes.length != 4) {
            throw new IllegalStateException(
                "Expected four corn leaf classes."
            );
        }

        Arrays.sort(classes);

        List<File> trainingImages = new ArrayList<>();

        for (String name : classes) {
            List<File> images = getImages(new File(trainDir, name));

            if (images.isEmpty() ||
                getImages(new File(valDir, name)).isEmpty()) {
                throw new IllegalStateException(
                    "Missing training or validation images: " + name
                );
            }

            trainingImages.addAll(images);
        }

        ResNetClassifier classifier = new ResNetClassifier();
        classifier.buildModel(classes.length);

        Random random = new Random(123);

        for (int epoch = 1; epoch <= EPOCHS; epoch++) {

            Collections.shuffle(trainingImages, random);

            for (int i = 0; i < trainingImages.size(); i += BATCH_SIZE) {

                int size = Math.min(
                    BATCH_SIZE, trainingImages.size() - i
                );

                INDArray[] batch = new INDArray[size];
                INDArray labels = Nd4j.zeros(size, classes.length);

                for (int j = 0; j < size; j++) {

                    File image = trainingImages.get(i + j);

                    int label = Arrays.asList(classes)
                        .indexOf(image.getParentFile().getName());

                    batch[j] = loadImage(image);
                    labels.putScalar(j, label, 1.0);
                }

                classifier.train(Nd4j.concat(0, batch), labels);
            }

            System.out.println("Epoch completed: " + epoch);
        }

        Files.createDirectories(Paths.get("models"));

        classifier.saveModel("models/corn_model.zip");

        Files.write(
            Paths.get("models/classes.txt"),
            Arrays.asList(classes)
        );

        org.deeplearning4j.nn.graph.ComputationGraph model =
            org.deeplearning4j.nn.graph.ComputationGraph.load(
                new File("models/corn_model.zip"), false
            );

        Evaluation evaluation = new Evaluation(classes.length);

        for (int i = 0; i < classes.length; i++) {

            for (File image : getImages(new File(valDir, classes[i]))) {

                INDArray actual = Nd4j.zeros(1, classes.length);
                actual.putScalar(0, i, 1.0);

                INDArray prediction =
                    model.outputSingle(loadImage(image));

                evaluation.eval(actual, prediction);
            }
        }

        System.out.println(evaluation.stats());
        System.out.println("Accuracy: " + evaluation.accuracy());
        System.out.println("Precision: " + evaluation.precision());
        System.out.println("Recall: " + evaluation.recall());
        System.out.println("F1 Score: " + evaluation.f1());
    }
}
