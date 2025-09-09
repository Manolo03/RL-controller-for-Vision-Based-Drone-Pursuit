# Download and unpack torch at configure time
message(STATUS "Getting Lib Torch...")

configure_file(
  cmake/torch_download.cmake
  ${PROJECT_SOURCE_DIR}/externals/torch-download/CMakeLists.txt)

execute_process(COMMAND ${CMAKE_COMMAND} -G "${CMAKE_GENERATOR}" .
  RESULT_VARIABLE result
  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}/externals/torch-download/
  OUTPUT_QUIET
  ERROR_QUIET)
if(result)
  message(FATAL_ERROR "CMake step for torch-cpp failed: ${result}")
endif()
execute_process(COMMAND ${CMAKE_COMMAND} --build .
  RESULT_VARIABLE result
  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}/externals/torch-download
  OUTPUT_QUIET
  ERROR_QUIET)
if(result)
  message(FATAL_ERROR "Build step for torch failed: ${result}")
endif()

message(STATUS "Torch downloaded!")

add_subdirectory(${PROJECT_SOURCE_DIR}/externals/torch-src/torch
                 ${PROJECT_SOURCE_DIR}/externals/torch-build
                 EXCLUDE_FROM_ALL)
target_compile_options(torch PRIVATE -w)

include_directories(SYSTEM "${PROJECT_SOURCE_DIR}/externals/torch-src/pytorch/include")
link_directories("${PROJECT_SOURCE_DIR}/externals/torch-build")