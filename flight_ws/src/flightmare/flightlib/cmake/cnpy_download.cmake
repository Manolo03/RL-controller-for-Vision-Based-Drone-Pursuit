cmake_minimum_required(VERSION 3.0.0)

project(cnpy-download)

include(ExternalProject)

ExternalProject_Add(cnpy
  GIT_REPOSITORY    https://github.com/rogersce/cnpy.git
  SOURCE_DIR        "${PROJECT_SOURCE_DIR}/externals/cnpy-src"
  GIT_TAG           master
  BINARY_DIR        "${PROJECT_SOURCE_DIR}/externals/cnpy-bin"
  CONFIGURE_COMMAND ""
  BUILD_COMMAND     ""
  INSTALL_COMMAND   ""
  TEST_COMMAND      ""
  UPDATE_DISCONNECTED ON
) 
