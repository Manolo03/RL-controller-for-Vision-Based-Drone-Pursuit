message(STATUS "Using prebuilt static agilib from $ENV{AGI_PATH}")

set(AGI_SOURCE_PATH "$ENV{AGI_PATH}")

# Include agilib headers
include_directories(SYSTEM "${AGI_SOURCE_PATH}/agilib/include")

# Link directory (optional if using full path in target_link_libraries)
link_directories("${AGI_SOURCE_PATH}/agilib/build")

# Set variable for later use in flightlib
set(AGILIB_STATIC_LIB "${AGI_SOURCE_PATH}/agilib/build/libagilib.a")

