# Download and unpack eigen at configure time
message(STATUS "Getting cnpy...")

configure_file(
  cmake/cnpy_download.cmake
  ${PROJECT_SOURCE_DIR}/externals/cnpy/CMakeLists.txt)

execute_process(COMMAND ${CMAKE_COMMAND} -G "${CMAKE_GENERATOR}" .
  RESULT_VARIABLE result
  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}/externals/cnpy
  OUTPUT_QUIET)
if(result)
  message(FATAL_ERROR "Download of cnpy failed: ${result}")
endif()
execute_process(COMMAND ${CMAKE_COMMAND} --build .
  RESULT_VARIABLE result
  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}/externals/cnpy
  OUTPUT_QUIET)
if(result)
  message(FATAL_ERROR "Build step for cnpy failed: ${result}")
endif()

message(STATUS "cnpy downloaded!")

add_subdirectory(${PROJECT_SOURCE_DIR}/externals/cnpy-src/
                 ${PROJECT_SOURCE_DIR}/externals/cnpy-build
                 EXCLUDE_FROM_ALL)
target_compile_options(cnpy PRIVATE -w)

include_directories(SYSTEM "${PROJECT_SOURCE_DIR}/externals/cnpy-src/")
link_directories("${PROJECT_SOURCE_DIR}/externals/cnpy")

# TODO check if needed
#set(EIGEN_INCLUDE_DIR ${PROJECT_SOURCE_DIR}/externals/eigen/eigen3)