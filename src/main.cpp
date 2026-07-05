// Demostraciones de la red neuronal:
//
//   neural_net xor        aprende la función XOR (el "hola mundo" de las redes)
//   neural_net digits     reconoce dígitos 0-9 en mapas de bits 5x7 con ruido
//   neural_net gradcheck  verifica los gradientes analíticos contra derivadas numéricas

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "network.hpp"

using nn::Network;
using nn::Vec;

// ---------------------------------------------------------------------------
// XOR: no es separable linealmente, así que sin capa oculta es imposible.
// ---------------------------------------------------------------------------

int run_xor() {
    std::vector<Vec> inputs = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    // Salida como clasificación de 2 clases: {falso, verdadero}.
    std::vector<Vec> targets = {{1, 0}, {0, 1}, {0, 1}, {1, 0}};

    Network net({2, 8, 2});
    std::printf("Entrenando XOR con arquitectura 2-8-2...\n\n");
    for (int epoch = 1; epoch <= 2000; ++epoch) {
        double loss = net.train_epoch(inputs, targets, 0.1);
        if (epoch % 400 == 0)
            std::printf("  epoca %4d | perdida %.4f\n", epoch, loss);
    }

    std::printf("\nResultados:\n");
    for (size_t i = 0; i < inputs.size(); ++i) {
        Vec out = net.predict(inputs[i]);
        std::printf("  %.0f XOR %.0f = %d  (confianza %.1f%%)\n",
                    inputs[i][0], inputs[i][1], net.predict_class(inputs[i]),
                    100.0 * out[net.predict_class(inputs[i])]);
    }
    double acc = net.accuracy(inputs, targets);
    std::printf("\nPrecision: %.0f%%\n", acc * 100.0);
    return acc == 1.0 ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Dígitos: fuente de mapa de bits 5x7 clásica. El dataset se genera aquí
// mismo añadiendo ruido (píxeles volteados), sin archivos externos.
// ---------------------------------------------------------------------------

const char* DIGIT_BITMAPS[10] = {
    "01110 10001 10011 10101 11001 10001 01110",  // 0
    "00100 01100 00100 00100 00100 00100 01110",  // 1
    "01110 10001 00001 00010 00100 01000 11111",  // 2
    "11111 00010 00100 00010 00001 10001 01110",  // 3
    "00010 00110 01010 10010 11111 00010 00010",  // 4
    "11111 10000 11110 00001 00001 10001 01110",  // 5
    "00110 01000 10000 11110 10001 10001 01110",  // 6
    "11111 00001 00010 00100 01000 01000 01000",  // 7
    "01110 10001 10001 01110 10001 10001 01110",  // 8
    "01110 10001 10001 01111 00001 00010 01100",  // 9
};

Vec bitmap_to_vec(const char* bitmap) {
    Vec v;
    for (const char* p = bitmap; *p; ++p)
        if (*p == '0' || *p == '1') v.push_back(*p - '0');
    return v;
}

Vec add_noise(const Vec& clean, double flip_probability, std::mt19937& rng) {
    std::uniform_real_distribution<double> coin(0.0, 1.0);
    Vec noisy = clean;
    for (double& pixel : noisy)
        if (coin(rng) < flip_probability) pixel = 1.0 - pixel;
    return noisy;
}

void print_digit(const Vec& v) {
    for (int row = 0; row < 7; ++row) {
        std::printf("    ");
        for (int col = 0; col < 5; ++col)
            std::printf("%s", v[row * 5 + col] > 0.5 ? "##" : "..");
        std::printf("\n");
    }
}

int run_digits() {
    std::mt19937 rng(7);

    std::vector<Vec> train_x, train_y, test_x, test_y;
    for (int digit = 0; digit < 10; ++digit) {
        Vec clean = bitmap_to_vec(DIGIT_BITMAPS[digit]);
        Vec one_hot(10, 0.0);
        one_hot[digit] = 1.0;
        // 200 variantes de entrenamiento y 50 de test por dígito, con un 8%
        // de píxeles volteados. Train y test se generan por separado: la red
        // nunca ve los ejemplos con los que se la evalúa.
        for (int k = 0; k < 200; ++k) {
            train_x.push_back(add_noise(clean, 0.08, rng));
            train_y.push_back(one_hot);
        }
        for (int k = 0; k < 50; ++k) {
            test_x.push_back(add_noise(clean, 0.08, rng));
            test_y.push_back(one_hot);
        }
    }

    Network net({35, 32, 10});
    std::printf("Entrenando reconocedor de digitos (35-32-10) con %zu ejemplos...\n\n",
                train_x.size());
    for (int epoch = 1; epoch <= 15; ++epoch) {
        double loss = net.train_epoch(train_x, train_y, 0.05);
        std::printf("  epoca %2d | perdida %.4f | precision test %.1f%%\n",
                    epoch, loss, 100.0 * net.accuracy(test_x, test_y));
    }

    double acc = net.accuracy(test_x, test_y);
    std::printf("\nPrecision final en test: %.1f%%\n", acc * 100.0);

    // Enseñar un ejemplo ruidoso y su predicción, para que se vea qué hace.
    std::printf("\nEjemplo: un '3' con ruido visto por la red:\n\n");
    Vec noisy_three = add_noise(bitmap_to_vec(DIGIT_BITMAPS[3]), 0.08, rng);
    print_digit(noisy_three);
    std::printf("\n  Prediccion de la red: %d\n", net.predict_class(noisy_three));

    return acc >= 0.95 ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Gradcheck: compara el gradiente analítico de backprop con la derivada
// numérica (f(w+eps) - f(w-eps)) / 2eps. Si backprop está bien implementado,
// la diferencia relativa debe ser minúscula (< 1e-6).
// ---------------------------------------------------------------------------

int run_gradcheck() {
    const double eps = 1e-6;
    Network net({4, 5, 3});
    std::mt19937 rng(123);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    Vec x(4), target(3, 0.0);
    for (double& v : x) v = dist(rng);
    target[1] = 1.0;

    // learning_rate = 0: calcula y guarda gradientes sin modificar pesos.
    net.backprop(x, target, 0.0);

    double max_rel_diff = 0.0;
    int checked = 0;
    for (auto& layer : net.layers()) {
        for (size_t j = 0; j < layer.weights.size(); ++j) {
            for (size_t i = 0; i < layer.weights[j].size(); ++i) {
                double original = layer.weights[j][i];
                layer.weights[j][i] = original + eps;
                double loss_plus = net.loss(x, target);
                layer.weights[j][i] = original - eps;
                double loss_minus = net.loss(x, target);
                layer.weights[j][i] = original;

                double numeric = (loss_plus - loss_minus) / (2.0 * eps);
                double analytic = layer.grad_weights[j][i];
                double denom = std::max(std::abs(numeric) + std::abs(analytic), 1e-12);
                max_rel_diff = std::max(max_rel_diff,
                                        std::abs(numeric - analytic) / denom);
                ++checked;
            }
        }
    }

    std::printf("Gradcheck: %d pesos comparados (analitico vs numerico)\n", checked);
    std::printf("Diferencia relativa maxima: %.2e\n", max_rel_diff);
    if (max_rel_diff < 1e-6) {
        std::printf("OK: backpropagation implementado correctamente.\n");
        return 0;
    }
    std::printf("FALLO: los gradientes no cuadran.\n");
    return 1;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "xor") == 0) return run_xor();
    if (argc == 2 && std::strcmp(argv[1], "digits") == 0) return run_digits();
    if (argc == 2 && std::strcmp(argv[1], "gradcheck") == 0) return run_gradcheck();

    std::printf("Red neuronal desde cero en C++ — uso:\n");
    std::printf("  neural_net xor        aprende la funcion XOR\n");
    std::printf("  neural_net digits     reconoce digitos 5x7 con ruido\n");
    std::printf("  neural_net gradcheck  verifica los gradientes de backprop\n");
    return 0;
}
