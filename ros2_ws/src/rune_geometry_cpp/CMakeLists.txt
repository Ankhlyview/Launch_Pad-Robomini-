cmake_minimum_required(VERSION 3.8)
project(rune_geometry_cpp)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

if(EXISTS "/usr/bin/python3")
  set(Python3_EXECUTABLE "/usr/bin/python3" CACHE FILEPATH "system python" FORCE)
endif()
find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED)

add_library(rune_geometry_cpp INTERFACE)
target_include_directories(rune_geometry_cpp INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(rune_geometry_cpp INTERFACE Eigen3::Eigen)
install(DIRECTORY include/ DESTINATION include)
install(TARGETS rune_geometry_cpp EXPORT rune_geometry_cpp)
ament_export_targets(rune_geometry_cpp HAS_LIBRARY_TARGET)
ament_export_include_directories(include)
ament_export_dependencies(Eigen3)
ament_package()
