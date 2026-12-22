package com.corn;

public class ModelTest {

    public static void main(String[] args) throws Exception {

        System.out.println("Loading ResNet50...");

        ResNetClassifier classifier = new ResNetClassifier();

        classifier.buildModel(4);

        System.out.println("Model initialization successful!");
    }
}
