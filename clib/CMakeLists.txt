

add_library(denox-cabi SHARED 
  ${CMAKE_CURRENT_SOURCE_DIR}/src/denox/denox.cpp
)

target_compile_features(denox-cabi PRIVATE cxx_std20)
target_compile_features(denox-cabi PROPERTIES CXX_STANDARD 20)
target_compile_features(denox-cabi PROPERTIES CXX_STANDARD_REQUIRED ON)
target_compile_features(denox-cabi PROPERTIES POSITION_INDEPENDENT_CODE ON)
if (DENOX_UNITY_BUILD)
  set_target_properties(denox-cabi PROPERTIES UNITY_BUILD ON)
endif()

set_target_properties(denox-cabi
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY
        "${PROJECT_BINARY_DIR}/lib"
)


foreach(cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set_target_properties(denox-cabi PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY_${cfg} ${PROJECT_BINARY_DIR}/lib
    )
endforeach()

target_include_directories(denox-cabi 
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(denox 
  PUBLIC
    denox_dnx
  PRIVATE
    denox_onnx
    png_static
    denox_compiler
    denox_common
    denox_spirv
    denox_database
    denox_runtime
    yaml-cpp::yaml-cpp
    denox::tracy
)





