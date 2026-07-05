// Red neuronal multicapa (MLP) implementada desde cero en C++17.
// Sin librerías externas: solo la biblioteca estándar.
//
// Arquitectura: capas densas con ReLU en las ocultas y softmax en la salida,
// entrenada con descenso de gradiente estocástico y entropía cruzada.

#pragma once

#include <random>
#include <vector>

namespace nn {

using Vec = std::vector<double>;
using Mat = std::vector<Vec>;

// Una capa densa. Guarda las activaciones del último forward y los gradientes
// del último backward: lo primero hace posible la retropropagación, lo segundo
// permite verificar los gradientes numéricamente (modo gradcheck).
struct Layer {
    Mat weights;  // [salida][entrada]
    Vec biases;   // [salida]
    bool is_output;

    Vec last_input;   // x que entró en el último forward
    Vec last_z;       // z = W·x + b antes de la activación
    Vec last_output;  // activación(z)

    Mat grad_weights;  // dL/dW del último backward
    Vec grad_biases;   // dL/db del último backward

    Layer(int in_size, int out_size, bool output_layer, std::mt19937& rng);

    Vec forward(const Vec& x);

    // Recibe dL/dz de esta capa, actualiza pesos con learning_rate y devuelve
    // dL/dx para que la capa anterior continúe la cadena.
    // Con learning_rate = 0 calcula gradientes sin tocar los pesos (gradcheck).
    Vec backward(const Vec& delta, double learning_rate);
};

class Network {
public:
    // sizes = {entradas, oculta1, ..., salidas}, p. ej. {35, 32, 10}
    explicit Network(const std::vector<int>& sizes, unsigned seed = 42);

    Vec predict(const Vec& x);
    int predict_class(const Vec& x);

    // Entrena una época completa (barajando) y devuelve la pérdida media.
    double train_epoch(const std::vector<Vec>& inputs,
                       const std::vector<Vec>& targets,
                       double learning_rate);

    double accuracy(const std::vector<Vec>& inputs, const std::vector<Vec>& targets);

    // Pérdida de entropía cruzada para una sola muestra.
    double loss(const Vec& x, const Vec& target);

    // Retropropaga una muestra. Con learning_rate = 0 solo calcula gradientes.
    void backprop(const Vec& x, const Vec& target, double learning_rate);

    std::vector<Layer>& layers() { return layers_; }

private:
    std::vector<Layer> layers_;
    std::mt19937 rng_;
};

}  // namespace nn
