# Red neuronal desde cero en C++

![C++](https://img.shields.io/badge/C%2B%2B-17-blue)
![Dependencies](https://img.shields.io/badge/dependencias-ninguna-green)
![License](https://img.shields.io/badge/Licencia-MIT-green)

Un perceptrón multicapa (MLP) con retropropagación implementado en C++17
**sin ninguna librería externa** — solo la biblioteca estándar. El objetivo es
demostrar que entiendo lo que frameworks como PyTorch hacen por debajo:
forward pass, backpropagation, softmax con entropía cruzada, inicialización
de He y descenso de gradiente estocástico, todo escrito a mano.

## Demos incluidas

| Comando | Qué hace |
|---|---|
| `neural_net xor` | Aprende la función XOR — el problema mínimo que exige capa oculta, porque no es separable linealmente |
| `neural_net digits` | Reconoce dígitos 0-9 en mapas de bits 5x7 con píxeles corruptos por ruido (~99% de precisión en test) |
| `neural_net gradcheck` | Verifica los gradientes de backprop contra derivadas numéricas — la prueba de fuego de que las matemáticas están bien |

El dataset de dígitos se genera dentro del propio programa (variantes con
ruido de una fuente de mapa de bits clásica), así que no hay archivos que
descargar: clonas, compilas y funciona.

```
Ejemplo: un '3' con ruido visto por la red:

    ##########
    ......##..
    ....##....
    ......##..    →  Prediccion de la red: 3
    ..........
    ........##
    ..######..
```

## Compilar y ejecutar

**Windows (MinGW):**
```bat
build.bat
neural_net.exe xor
```

**Linux / Mac:**
```bash
make
./neural_net digits
```

**Con CMake (cualquier plataforma):**
```bash
cmake -B build && cmake --build build
```

## Decisiones de diseño

- **Cero dependencias.** Ni Eigen, ni BLAS: los pesos son `std::vector` y las
  multiplicaciones están escritas a mano. Menos eficiente que una librería de
  álgebra, pero aquí el rendimiento no es el objetivo — la claridad sí.
- **Gradcheck como ciudadano de primera.** La forma clásica de equivocarse
  implementando backprop es que "parece que entrena" pero los gradientes están
  sutilmente mal. El modo `gradcheck` compara cada gradiente analítico con su
  derivada numérica `(f(w+ε) − f(w−ε)) / 2ε`; la diferencia relativa máxima
  queda por debajo de 1e-7.
- **Softmax + entropía cruzada en la salida.** Además de ser lo correcto para
  clasificación, su gradiente conjunto se simplifica a `predicción − objetivo`,
  uno de los resultados más elegantes del área.
- **ReLU + inicialización de He en las ocultas.** La pareja estándar: He
  compensa la varianza que ReLU recorta.
- **Train y test generados por separado.** La red jamás ve los ejemplos con
  los que se evalúa; la precisión reportada es sobre ruido nuevo.

## Estructura

```
neural-net-cpp/
├── src/
│   ├── network.hpp     # Interfaz: Layer y Network
│   ├── network.cpp     # Forward, backprop, SGD, softmax, He init
│   └── main.cpp        # Las tres demos (xor, digits, gradcheck)
├── Makefile            # Linux/Mac
├── build.bat           # Windows con MinGW
└── CMakeLists.txt      # Cualquier plataforma
```

## Qué NO es esto

No es una librería para usar en producción (para eso están PyTorch y compañía).
Es el equivalente a desmontar un motor para entender cómo funciona: cada
fórmula de backpropagation está escrita a mano y verificada numéricamente.

## Licencia

MIT — puedes usar este código libremente citando la fuente.
