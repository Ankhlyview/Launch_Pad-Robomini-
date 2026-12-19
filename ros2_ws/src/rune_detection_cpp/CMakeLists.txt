cmake_minimum_required(VERSION 3.8)
project(rune_detection_cpp)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()
if(EXISTS "/usr/bin/python3")
  set(Python3_EXECUTABLE "/usr/bin/python3" CACHE FILEPATH "system python" FORCE)
endif()
find_package(ament_cmake REQUIRED)
find_package(OpenCV REQUIRED)

add_library(rune_detection_cpp src/detection.cpp)
target_include_directories(rune_detection_cpp PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(rune_detection_cpp PUBLIC ${OpenCV_LIBS})
install(TARGETS rune_detection_cpp EXPORT rune_detection_cpp
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)
ament_export_targets(rune_detection_cpp HAS_LIBRARY_TARGET)
ament_export_dependencies(OpenCV)
ament_package()
