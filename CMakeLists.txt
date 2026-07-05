cmake_minimum_required(VERSION 3.15)
project(neural_net_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(neural_net src/main.cpp src/network.cpp)

if(MSVC)
    target_compile_options(neural_net PRIVATE /W4 /O2)
else()
    target_compile_options(neural_net PRIVATE -Wall -Wextra -O2)
endif()
