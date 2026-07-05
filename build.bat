@echo off
rem Compilar con MinGW (g++) en Windows
g++ -std=c++17 -O2 -Wall -Wextra src\main.cpp src\network.cpp -o neural_net.exe
if %errorlevel% neq 0 (
    echo Error de compilacion
    exit /b 1
)
echo Compilado: neural_net.exe
echo Prueba:    neural_net.exe xor
