#include "network.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace nn {

namespace {

double relu(double z) { return z > 0.0 ? z : 0.0; }
double relu_derivative(double z) { return z > 0.0 ? 1.0 : 0.0; }

// Softmax con el truco de restar el máximo para no desbordar exp().
Vec softmax(const Vec& z) {
    double max_z = *std::max_element(z.begin(), z.end());
    Vec out(z.size());
    double sum = 0.0;
    for (size_t i = 0; i < z.size(); ++i) {
        out[i] = std::exp(z[i] - max_z);
        sum += out[i];
    }
    for (double& v : out) v /= sum;
    return out;
}

}  // namespace

Layer::Layer(int in_size, int out_size, bool output_layer, std::mt19937& rng)
    : is_output(output_layer) {
    // Inicialización de He: adecuada para ReLU, evita que las activaciones
    // se apaguen o exploten al apilar capas.
    std::normal_distribution<double> dist(0.0, std::sqrt(2.0 / in_size));
    weights.assign(out_size, Vec(in_size));
    for (auto& row : weights)
        for (double& w : row) w = dist(rng);
    biases.assign(out_size, 0.0);
}

Vec Layer::forward(const Vec& x) {
    last_input = x;
    last_z.assign(weights.size(), 0.0);
    for (size_t j = 0; j < weights.size(); ++j) {
        double z = biases[j];
        for (size_t i = 0; i < x.size(); ++i) z += weights[j][i] * x[i];
        last_z[j] = z;
    }
    if (is_output) {
        last_output = softmax(last_z);
    } else {
        last_output.resize(last_z.size());
        std::transform(last_z.begin(), last_z.end(), last_output.begin(), relu);
    }
    return last_output;
}

Vec Layer::backward(const Vec& delta, double learning_rate) {
    // delta = dL/dz de esta capa (para softmax + entropía cruzada, la capa
    // de salida recibe directamente predicción - objetivo).
    grad_weights.assign(weights.size(), Vec(last_input.size()));
    grad_biases.assign(biases.size(), 0.0);

    Vec delta_prev(last_input.size(), 0.0);
    for (size_t j = 0; j < weights.size(); ++j) {
        grad_biases[j] = delta[j];
        for (size_t i = 0; i < last_input.size(); ++i) {
            grad_weights[j][i] = delta[j] * last_input[i];
            delta_prev[i] += weights[j][i] * delta[j];
        }
    }

    if (learning_rate != 0.0) {
        for (size_t j = 0; j < weights.size(); ++j) {
            biases[j] -= learning_rate * grad_biases[j];
            for (size_t i = 0; i < last_input.size(); ++i)
                weights[j][i] -= learning_rate * grad_weights[j][i];
        }
    }
    return delta_prev;
}

Network::Network(const std::vector<int>& sizes, unsigned seed) : rng_(seed) {
    for (size_t i = 0; i + 1 < sizes.size(); ++i)
        layers_.emplace_back(sizes[i], sizes[i + 1], i + 2 == sizes.size(), rng_);
}

Vec Network::predict(const Vec& x) {
    Vec activation = x;
    for (auto& layer : layers_) activation = layer.forward(activation);
    return activation;
}

int Network::predict_class(const Vec& x) {
    Vec out = predict(x);
    return static_cast<int>(std::max_element(out.begin(), out.end()) - out.begin());
}

double Network::loss(const Vec& x, const Vec& target) {
    Vec out = predict(x);
    double l = 0.0;
    for (size_t i = 0; i < target.size(); ++i)
        if (target[i] > 0.0) l -= target[i] * std::log(std::max(out[i], 1e-12));
    return l;
}

void Network::backprop(const Vec& x, const Vec& target, double learning_rate) {
    Vec out = predict(x);

    // Gradiente de softmax + entropía cruzada respecto a z: out - target.
    Vec delta(out.size());
    for (size_t i = 0; i < out.size(); ++i) delta[i] = out[i] - target[i];

    for (int l = static_cast<int>(layers_.size()) - 1; l >= 0; --l) {
        delta = layers_[l].backward(delta, learning_rate);
        // Las capas ocultas reciben dL/dx de la capa siguiente; convertirlo
        // en dL/dz aplicando la derivada de ReLU.
        if (l > 0) {
            const Vec& z = layers_[l - 1].last_z;
            for (size_t i = 0; i < delta.size(); ++i)
                delta[i] *= relu_derivative(z[i]);
        }
    }
}

double Network::train_epoch(const std::vector<Vec>& inputs,
                            const std::vector<Vec>& targets,
                            double learning_rate) {
    std::vector<size_t> order(inputs.size());
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng_);

    double total_loss = 0.0;
    for (size_t idx : order) {
        total_loss += loss(inputs[idx], targets[idx]);
        backprop(inputs[idx], targets[idx], learning_rate);
    }
    return total_loss / static_cast<double>(inputs.size());
}

double Network::accuracy(const std::vector<Vec>& inputs, const std::vector<Vec>& targets) {
    int correct = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
        int expected = static_cast<int>(
            std::max_element(targets[i].begin(), targets[i].end()) - targets[i].begin());
        if (predict_class(inputs[i]) == expected) ++correct;
    }
    return static_cast<double>(correct) / static_cast<double>(inputs.size());
}

}  // namespace nn
