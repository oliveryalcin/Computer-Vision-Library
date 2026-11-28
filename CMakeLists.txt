cmake_minimum_required(VERSION 3.16)

project(ComputerVisionLibrary
    VERSION 1.0
    LANGUAGES CXX
)

# C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Find OpenCV
find_package(OpenCV REQUIRED)

# Executable target
add_executable(ComputerVisionLibrary
    main.cpp
    src/FastDetector.cpp
    src/SIFT.cpp
    # Add src/BRIEF.cpp here if/when you create it
)

# Include directories
target_include_directories(ComputerVisionLibrary PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

# Link OpenCV (modern imported targets with fallback)
if(TARGET opencv_core)
    target_link_libraries(ComputerVisionLibrary PRIVATE ${OpenCV_LIBS})
else()
    target_link_libraries(ComputerVisionLibrary PRIVATE ${OpenCV_LIBS})
endif()

# Compiler warnings
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(ComputerVisionLibrary PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()

# Optional: define data directory path for easy loading in C++
target_compile_definitions(ComputerVisionLibrary PRIVATE
    DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
)