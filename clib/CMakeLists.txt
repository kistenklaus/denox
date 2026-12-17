

add_library(denox-capi SHARED
  ${CMAKE_CURRENT_SOURCE_DIR}/src/denox/denox.cpp
)

set_target_properties(denox-capi PROPERTIES CXX_STANDARD 20)
set_target_properties(denox-capi PROPERTIES CXX_STANDARD_REQUIRED ON)
set_target_properties(denox-capi PROPERTIES POSITION_INDEPENDENT_CODE ON)
if (DENOX_UNITY_BUILD)
  set_target_properties(denox-capi PROPERTIES UNITY_BUILD ON)
endif()

set_target_properties(denox-capi PROPERTIES
  OUTPUT_NAME "denox"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)


foreach(cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
  set_target_properties(denox-capi PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY_${cfg} ${PROJECT_BINARY_DIR}/lib
    )
endforeach()

target_include_directories(denox-capi
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
  PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(denox-capi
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
)

if (DENOX_STATIC_LIBSTDCPP)
  target_link_options(denox-capi PRIVATE
    -static-libstdc++
  )
endif()

install(TARGETS denox-capi
  LIBRARY DESTINATION lib
  COMPONENT denox-capi
  RUNTIME DESTINATION bin
  COMPONENT denox-capi
)




