message(STATUS "ODR_checker dir: ${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(ODR_checker
    ODR_checker.cpp
    ODR_TU_1.cpp
    ODR_TU_2.cpp
)

target_include_directories(ODR_checker PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(ODR_checker PRIVATE FLUID_DECOMPOSITION)

target_compile_options(ODR_checker PRIVATE ${FLUID_ARCH})