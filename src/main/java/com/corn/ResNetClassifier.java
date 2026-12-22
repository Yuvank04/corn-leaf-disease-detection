package com.corn;

import org.deeplearning4j.nn.graph.ComputationGraph;
import org.deeplearning4j.zoo.model.ResNet50;
import org.deeplearning4j.zoo.PretrainedType;
import org.deeplearning4j.nn.transferlearning.TransferLearning;
import org.deeplearning4j.nn.transferlearning.FineTuneConfiguration;
import org.deeplearning4j.nn.conf.layers.OutputLayer;
import org.deeplearning4j.nn.weights.WeightInit;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.lossfunctions.LossFunctions;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import java.io.File;

public class ResNetClassifier {

    private ComputationGraph model;

    public void buildModel(int classes) throws Exception {

        ComputationGraph pretrained = (ComputationGraph)
            ResNet50.builder().build()
                .initPretrained(PretrainedType.IMAGENET);

        FineTuneConfiguration config =
            new FineTuneConfiguration.Builder()
                .updater(new Adam(0.001))
                .seed(123)
                .build();

        String output = pretrained.getConfiguration()
            .getNetworkOutputs().get(0);

        String previous = pretrained.getConfiguration()
            .getVertexInputs().get(output).get(0);

        model = new TransferLearning.GraphBuilder(pretrained)
            .fineTuneConfiguration(config)
            .setFeatureExtractor(previous)
            .removeVertexKeepConnections(output)
            .addLayer(output,
                new OutputLayer.Builder(
                    LossFunctions.LossFunction.MCXENT)
                    .nIn(2048)
                    .nOut(classes)
                    .weightInit(WeightInit.XAVIER)
                    .activation(Activation.SOFTMAX)
                    .build(),
                previous)
            .setOutputs(output)
            .build();

        System.out.println("ResNet50 classifier initialized.");
    }

    public void train(INDArray images, INDArray labels) {
        model.fit(new INDArray[]{images},
                  new INDArray[]{labels});
    }

    public void saveModel(String path) throws Exception {
        model.save(new File(path), true);
    }

    public void loadModel(String path) throws Exception {
        model = ComputationGraph.load(new File(path), true);
    }

    public void predict(File image, String[] classes)
            throws Exception {

        float[][][] pixels = Main.preprocessImage(image);

        INDArray input = Nd4j.create(pixels)
            .permute(2, 0, 1)
            .dup()
            .reshape(1, 3, 224, 224);

        INDArray result = model.outputSingle(input);

        int index = result.argMax(1).getInt(0);

        double confidence = result.getDouble(0, index) * 100;

        System.out.println("Prediction: " + classes[index]);
        System.out.printf("Confidence: %.2f%%%n", confidence);
    }
}
