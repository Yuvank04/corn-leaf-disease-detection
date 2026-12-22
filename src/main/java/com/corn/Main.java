package com.corn;

import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.*;
import java.nio.file.*;
import java.util.*;
import javax.imageio.ImageIO;

public class Main {

    static final int IMAGE_SIZE = 224;
    static final double TRAIN_RATIO = 0.8;
    static final Random random = new Random(123);

    public static void prepareDataset(Path dataset) throws IOException {

        try (var directories = Files.list(dataset)) {
            for (Path folder : directories.filter(Files::isDirectory).toList()) {

                String name = folder.getFileName().toString();

                if (!name.toLowerCase().contains("corn") &&
                    !name.toLowerCase().contains("maize")) {
                    continue;
                }

                List<Path> images;

                try (var files = Files.list(folder)) {
                    images = new ArrayList<>(files
                        .filter(Files::isRegularFile)
                        .filter(p -> p.toString().toLowerCase()
                        .matches(".*\\.(jpg|jpeg|png)$"))
                        .sorted()
                        .toList());
                }

                Collections.shuffle(images, random);

                int split = images.size() - images.size() / 5;

                System.out.println("Class: " + name);
                System.out.println("Training: " + split);
                System.out.println("Validation: " + (images.size() - split));

                for (int i = 0; i < images.size(); i++) {

                    String type = i < split ? "train" : "val";

                    Path destination = Paths.get(
                        "corn_dataset", type, name
                    );

                    Files.createDirectories(destination);

                    Files.copy(
                        images.get(i),
                        destination.resolve(images.get(i).getFileName()),
                        StandardCopyOption.REPLACE_EXISTING
                    );
                }
            }
        }
    }

    public static float[][][] preprocessImage(File file)
            throws IOException {

        BufferedImage original = ImageIO.read(file);

        if (original == null) {
            throw new IOException("Invalid image");
        }

        BufferedImage resized = new BufferedImage(
            IMAGE_SIZE, IMAGE_SIZE, BufferedImage.TYPE_INT_RGB
        );

        Graphics2D graphics = resized.createGraphics();
        graphics.drawImage(original, 0, 0, IMAGE_SIZE, IMAGE_SIZE, null);
        graphics.dispose();

        float[][][] pixels = new float[IMAGE_SIZE][IMAGE_SIZE][3];

        for (int y = 0; y < IMAGE_SIZE; y++) {
            for (int x = 0; x < IMAGE_SIZE; x++) {

                int rgb = resized.getRGB(x, y);

                int red = (rgb >> 16) & 255;
                int green = (rgb >> 8) & 255;
                int blue = rgb & 255;

                pixels[y][x][0] = blue - 103.939f;
                pixels[y][x][1] = green - 116.779f;
                pixels[y][x][2] = red - 123.680f;
            }
        }

        return pixels;
    }

    public static void main(String[] args) throws IOException {

        System.out.println("Corn Leaf Disease Detection");
        System.out.println("Java implementation");

        if (args.length == 0) {
            System.out.println("Provide the PlantVillage segmented folder.");
            return;
        }

        Path dataset = Paths.get(args[0]);

        if (!Files.isDirectory(dataset)) {
            System.out.println("Dataset directory not found.");
            return;
        }

        prepareDataset(dataset);
        System.out.println("Dataset preparation completed.");
    }
}
