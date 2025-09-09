cmake_minimum_required(VERSION 3.0)

project(torch-download NONE)

include(ExternalProject)

ExternalProject_Add(libtorch
  GIT_REPOSITORY    git@github.com:pytorch/pytorch.git
  GIT_TAG           master
  SOURCE_DIR        "${PROJECT_SOURCE_DIR}/externals/torch-src"
  BINARY_DIR        "${PROJECT_SOURCE_DIR}/externals/torch-bin"
  CONFIGURE_COMMAND ""
  BUILD_COMMAND     ""
  INSTALL_COMMAND   ""
  TEST_COMMAND      ""
  UPDATE_DISCONNECTED ON
) 
