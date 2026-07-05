CXX ?= g++
CXXFLAGS = -std=c++17 -O2 -Wall -Wextra

neural_net: src/main.cpp src/network.cpp src/network.hpp
	$(CXX) $(CXXFLAGS) src/main.cpp src/network.cpp -o neural_net

.PHONY: clean test
clean:
	rm -f neural_net neural_net.exe

test: neural_net
	./neural_net gradcheck
	./neural_net xor
	./neural_net digits
