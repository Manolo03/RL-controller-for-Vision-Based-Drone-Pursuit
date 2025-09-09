# Download and unpack agilicious at configure time
message(STATUS "Getting RPG agilicious...")

set(AGI_SOURCE_PATH "$ENV{AGI_PATH}")

# add_subdirectory(${AGI_SOURCE_PATH}/agilib
#                  ${AGI_SOURCE_PATH}/agilib/build
#                  EXCLUDE_FROM_ALL)
# target_compile_options(agilib PRIVATE -w)

include_directories(SYSTEM " ${AGI_SOURCE_PATH}/agilib/include ")
link_directories(" ${AGI_SOURCE_PATH}/agilib/build " )

# Ensure agilib is linked correctly
find_library(AGILIB_LIBRARY NAMES agilib PATHS "${AGI_SOURCE_PATH}/agilib/build" NO_DEFAULT_PATH)

if(NOT AGILIB_LIBRARY)
  message(FATAL_ERROR "agilib library not found at ${AGI_SOURCE_PATH}/agilib/build")
else()
  message(STATUS "Found agilib library at ${AGILIB_LIBRARY}")
endif()

# Acados

add_library(hpipm_lib SHARED IMPORTED)
set_target_properties(hpipm_lib PROPERTIES
  INTERFACE_INCLUDE_DIRECTORIES ${AGI_SOURCE_PATH}/agilib/externals/acados-src/external/hpipm/include
  IMPORTED_LOCATION ${AGI_SOURCE_PATH}/agilib/externals/acados-src/lib/libhpipm.so)

add_library(blasfeo_lib SHARED IMPORTED)
set_target_properties(blasfeo_lib PROPERTIES
  INTERFACE_INCLUDE_DIRECTORIES ${AGI_SOURCE_PATH}/agilib/externals/acados-src/external/blasfeo/include
  IMPORTED_LOCATION ${AGI_SOURCE_PATH}/agilib/externals/acados-src/lib/libblasfeo.so)

add_library(acados_lib SHARED IMPORTED)
set_target_properties(acados_lib PROPERTIES
  INTERFACE_INCLUDE_DIRECTORIES ${AGI_SOURCE_PATH}/agilib/externals/acados-src/include
  IMPORTED_LOCATION ${AGI_SOURCE_PATH}/agilib/externals/acados-src/lib/libacados.so)

set(acados_INCLUDE_DIR "${AGI_SOURCE_PATH}/agilib/externals/acados-src/include"
  "${AGI_SOURCE_PATH}/agilib/externals/acados-src/external/blasfeo/include"
  "${AGI_SOURCE_PATH}/agilib/externals/acados-src/external/hpipm/include")

set(acados_LIB_DIR "${AGI_SOURCE_PATH}/agilib/externals/acados-src/lib")


add_library(acados_agi INTERFACE IMPORTED GLOBAL)
target_link_libraries(acados_agi INTERFACE hpipm_lib blasfeo_lib acados_lib)
