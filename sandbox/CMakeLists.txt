
add_executable(denox-sandbox EXCLUDE_FROM_ALL
  ${CMAKE_CURRENT_SOURCE_DIR}/main.cpp
)

target_compile_features(denox-sandbox PUBLIC cxx_std_20)
set_target_properties(denox-sandbox PROPERTIES CXX_STANDARD 20)
set_target_properties(denox-sandbox PROPERTIES CXX_STANDARD_REQUIRED ON)
set_target_properties(denox-sandbox PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(denox-sandbox PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(denox-sandbox 
  PUBLIC
    denox_compiler
    denox_common
    denox_spirv
    denox_database
    denox_runtime
    denox-capi
)

if(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
  denox_enable_strict_warnings(denox-sandbox)
endif()

if (DENOX_SAN) 
  target_compile_options(denox-sandbox PRIVATE -fsanitize=undefined -fsanitize=address)
  target_link_options(denox-sandbox PRIVATE -fsanitize=undefined -fsanitize=address)
endif()
