cmake_minimum_required(VERSION 3.16 FATAL_ERROR)
set(SCI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../tools/native/sci-install/lib/cmake/SCI" CACHE PATH "Native SCI installation")
project(VFL CXX C)

set(CMAKE_CXX_STANDARD 17)
add_definitions(-w)
include(GNUInstallDirs)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR})
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR})
set_directory_properties(PROPERTIES CLEAN_NO_CUSTOM 1)
find_package(Eigen3 REQUIRED NO_MODULE)
find_path(EZBOOST_OMP_INCLUDE omp.h HINTS /opt/homebrew/opt/libomp/include /usr/local/opt/libomp/include)
include_directories(${EZBOOST_OMP_INCLUDE})
set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type")

find_package(Threads)
find_package(cppzmq REQUIRED)
find_package(SCI CONFIG REQUIRED)
link_libraries(Eigen3::Eigen)

add_executable(party Party.cc utils_party.hpp utils_common.hpp xg_boost.hpp)
target_link_libraries(
    party
    PRIVATE cppzmq ${CMAKE_THREAD_LIBS_INIT}
)
add_executable(user User.cc utils_user.hpp utils_common.hpp)
target_link_libraries(
    user
    PRIVATE cppzmq ${CMAKE_THREAD_LIBS_INIT}
)
add_executable(S1 Server1.cc utils_server.hpp utils_common.hpp xg_boost.hpp)
target_link_libraries(
	S1
    PRIVATE cppzmq ${CMAKE_THREAD_LIBS_INIT}
	SCI::SCI-BuildingBlocks
	SCI::SCI-utils
	SCI::SCI-LinearOT
	SCI::SCI-NonLinear
    SCI::SCI-FloatingPoint
)

add_executable(S2 Server2.cc utils_server.hpp utils_common.hpp xg_boost.hpp)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(S1 PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(S2 PRIVATE OpenMP::OpenMP_CXX)
endif()
target_link_libraries(
	S2
    PRIVATE cppzmq ${CMAKE_THREAD_LIBS_INIT}
	SCI::SCI-BuildingBlocks
	SCI::SCI-utils
	SCI::SCI-LinearOT
	SCI::SCI-NonLinear
    SCI::SCI-FloatingPoint
)

add_executable(sci_probe sci_probe.cc)
target_link_libraries(sci_probe PRIVATE cppzmq Threads::Threads
    SCI::SCI-BuildingBlocks SCI::SCI-utils SCI::SCI-LinearOT
    SCI::SCI-NonLinear SCI::SCI-FloatingPoint)
