# assimilation: the state of a system known through a model of its motion and measurements of it (decision 0040).
add_library(tyche_assimilation INTERFACE)
add_library(tyche::assimilation ALIAS tyche_assimilation)
target_include_directories(tyche_assimilation INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(tyche_assimilation INTERFACE cxx_std_20)
target_link_libraries(tyche_assimilation INTERFACE calx::linalg calx::random calx::solvers)
if(TYCHE_CHECKS)
  tyche_add_check(check_tyche_assimilation SOURCES tests/check_assimilation.cpp LIBRARIES tyche::assimilation calx::random)
endif()
