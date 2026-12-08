cmake_minimum_required(VERSION 3.16)
project(BowlingBiomechanics VERSION 1.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED)

add_executable(bowler_engine src/main.cpp)
target_include_directories(bowler_engine PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${OpenCV_INCLUDE_DIRS})
target_link_libraries(bowler_engine PRIVATE ${OpenCV_LIBS})

if(MSVC)
    target_compile_options(bowler_engine PRIVATE /W4)
else()
    target_compile_options(bowler_engine PRIVATE -Wall -Wextra -Wpedantic)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(test_biomechanics tests/test_biomechanics.cpp)
    target_include_directories(test_biomechanics PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(test_biomechanics PRIVATE ${OpenCV_LIBS})
    add_test(NAME BiomechanicsUnitTests COMMAND test_biomechanics)
endif()
