package com.corn;

import org.deeplearning4j.nn.conf.NeuralNetConfiguration;
import org.deeplearning4j.nn.conf.inputs.InputType;
import org.deeplearning4j.nn.conf.layers.*;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.nn.weights.WeightInit;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.lossfunctions.LossFunctions;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.api.ndarray.INDArray;

public class DCGAN {

    public static final int LATENT_DIM = 100;
    public static final int IMAGE_SIZE = 64;

    public static MultiLayerNetwork buildGenerator() {

        var config = new NeuralNetConfiguration.Builder()
            .seed(123)
            .weightInit(WeightInit.XAVIER)
            .updater(new Adam(0.0002, 0.5, 0.999, 1e-8))
            .list()

            .layer(new Deconvolution2D.Builder(4, 4)
                .nIn(LATENT_DIM).nOut(256)
                .stride(1, 1)
                .activation(Activation.RELU)
                .build())

            .layer(new BatchNormalization.Builder()
                .nOut(256).build())

            .layer(new Deconvolution2D.Builder(4, 4)
                .nIn(256).nOut(128)
                .stride(2, 2).padding(1, 1)
                .activation(Activation.RELU)
                .build())

            .layer(new BatchNormalization.Builder()
                .nOut(128).build())

            .layer(new Deconvolution2D.Builder(4, 4)
                .nIn(128).nOut(64)
                .stride(2, 2).padding(1, 1)
                .activation(Activation.RELU)
                .build())

            .layer(new Deconvolution2D.Builder(4, 4)
                .nIn(64).nOut(32)
                .stride(2, 2).padding(1, 1)
                .activation(Activation.RELU)
                .build())

            .layer(new Deconvolution2D.Builder(4, 4)
                .nIn(32).nOut(3)
                .stride(2, 2).padding(1, 1)
                .activation(Activation.TANH)
                .build())

            .setInputType(InputType.convolutional(1, 1, LATENT_DIM))
            .build();

        MultiLayerNetwork generator = new MultiLayerNetwork(config);
        generator.init();

        return generator;
    }

    public static MultiLayerNetwork buildDiscriminator() {

        var config = new NeuralNetConfiguration.Builder()
            .seed(123)
            .weightInit(WeightInit.XAVIER)
            .updater(new Adam(0.0002, 0.5, 0.999, 1e-8))
            .list()

            .layer(new ConvolutionLayer.Builder(4, 4)
                .nIn(3).nOut(64)
                .stride(2, 2).padding(1, 1)
                .activation(Activation.LEAKYRELU)
                .build())

            .layer(new DropoutLayer.Builder(0.7).build())

            .layer(new ConvolutionLayer.Builder(4, 4)
                .nIn(64).nOut(128)
                .stride(2, 2).padding(1, 1)
                .activation(Activation.LEAKYRELU)
                .build())

            .layer(new ConvolutionLayer.Builder(4, 4)
                .nIn(128).nOut(256)
                .stride(2, 2).padding(1, 1)
                .activation(Activation.LEAKYRELU)
                .build())

            .layer(new OutputLayer.Builder(
                LossFunctions.LossFunction.XENT)
                .nOut(1)
                .activation(Activation.SIGMOID)
                .build())

            .setInputType(InputType.convolutional(64, 64, 3))
            .build();

        MultiLayerNetwork discriminator =
            new MultiLayerNetwork(config);

        discriminator.init();

        return discriminator;
    }

    public static INDArray generateNoise(int batchSize) {
        return Nd4j.randn(batchSize, LATENT_DIM, 1, 1);
    }

    public static void main(String[] args) {

        MultiLayerNetwork generator = buildGenerator();
        MultiLayerNetwork discriminator = buildDiscriminator();

        INDArray noise = generateNoise(1);
        INDArray generated = generator.output(noise, false);

        System.out.println("Generator initialized.");
        System.out.println("Generated image shape: " +
            java.util.Arrays.toString(generated.shape()));

        INDArray result = discriminator.output(generated, false);

        System.out.println("Discriminator initialized.");
        System.out.println("Discriminator output: " + result);
        System.out.println("DCGAN architecture test completed.");
    }
}
