cmake_minimum_required(VERSION 3.0)

project(agilib-download NONE)

include(ExternalProject)

ExternalProject_Add(agilib
  GIT_REPOSITORY    git@github.com:uzh-rpg/agilicious.git
  SOURCE_DIR        "${PROJECT_SOURCE_DIR}/externals/agilib-src"
  GIT_TAG           ar/acados_mpcc_nonlinear_ls
  BINARY_DIR        "${PROJECT_SOURCE_DIR}/externals/agilib-bin"
  CONFIGURE_COMMAND ""
  BUILD_COMMAND     ""
  INSTALL_COMMAND   ""
  TEST_COMMAND      ""
  UPDATE_DISCONNECTED ON
) 
