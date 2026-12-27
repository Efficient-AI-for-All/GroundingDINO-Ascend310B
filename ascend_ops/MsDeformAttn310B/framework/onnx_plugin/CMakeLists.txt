aux_source_directory(${CMAKE_CURRENT_SOURCE_DIR} plugin_srcs)

set(NLOHMANN_JSON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party")

message(STATUS "npu_op_library has no ONNX_PLUGIN; building cust_onnx_parsers as SHARED")
add_library(cust_onnx_parsers SHARED ${plugin_srcs})
target_compile_options(cust_onnx_parsers PRIVATE
    -O2 -Wno-deprecated-declarations -Dgoogle=ascend_private)
target_include_directories(cust_onnx_parsers PRIVATE
    "${NLOHMANN_JSON_DIR}"
    "${ASCEND_CANN_PACKAGE_PATH}/include"
)
if(TARGET intf_pub)
    target_link_libraries(cust_onnx_parsers PRIVATE intf_pub)
else()
    target_link_directories(cust_onnx_parsers PRIVATE
        "${ASCEND_CANN_PACKAGE_PATH}/lib64"
        "${ASCEND_CANN_PACKAGE_PATH}/lib")
    target_link_libraries(cust_onnx_parsers PRIVATE register graph)
endif()
foreach(_pkg_tgt binary package)
    if(TARGET ${_pkg_tgt})
        add_dependencies(${_pkg_tgt} cust_onnx_parsers)
    endif()
endforeach()
set(_ONNX_PKG_DIR "${CMAKE_BINARY_DIR}/packages/vendors/${package_name}/framework/onnx")
add_custom_command(TARGET cust_onnx_parsers POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${_ONNX_PKG_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:cust_onnx_parsers> "${_ONNX_PKG_DIR}/"
    COMMENT "Copy ONNX parser into custom opp package"
)
