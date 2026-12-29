cmake_minimum_required(VERSION 3.16)
project(VectorForge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_compile_options(-O3 -Wall -Wextra)

include_directories(include)

add_library(vectorforge_core
    src/metrics.cpp
    src/brute_force.cpp
    src/ivf_index.cpp
)

enable_testing()

add_executable(test_metrics tests/test_metrics.cpp)
target_link_libraries(test_metrics PRIVATE vectorforge_core)
add_test(NAME test_metrics COMMAND test_metrics)

add_executable(test_brute_force tests/test_brute_force.cpp)
target_link_libraries(test_brute_force PRIVATE vectorforge_core)
add_test(NAME test_brute_force COMMAND test_brute_force)

add_executable(test_ivf tests/test_ivf.cpp)
target_link_libraries(test_ivf PRIVATE vectorforge_core)
add_test(NAME test_ivf COMMAND test_ivf)

add_executable(benchmark_runner benchmarks/benchmark_runner.cpp)
target_link_libraries(benchmark_runner PRIVATE vectorforge_core)