package com.corn;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Paths;

public class DiseasePrediction {

    public static void main(String[] args) throws Exception {

        if (args.length == 0) {
            System.out.println("Please provide a corn leaf image path.");
            return;
        }

        File image = new File(args[0]);
        File model = new File("models/corn_model.zip");
        File labels = new File("models/classes.txt");

        if (!image.isFile()) {
            System.out.println("Image not found.");
            return;
        }

        if (!model.isFile() || !labels.isFile()) {
            System.out.println("Train the model before prediction.");
            return;
        }

        String[] classes = Files.readAllLines(
            Paths.get("models/classes.txt")
        ).toArray(new String[0]);

        ResNetClassifier classifier = new ResNetClassifier();

        classifier.loadModel(model.getPath());

        System.out.println("Corn Leaf Disease Detection");
        System.out.println("Image: " + image.getName());

        classifier.predict(image, classes);
    }
}
