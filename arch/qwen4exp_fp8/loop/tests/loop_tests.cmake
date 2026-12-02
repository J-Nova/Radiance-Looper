# Radiance Looper's tests (docs/LOOP.md), registered from tests/CMakeLists.txt by one marked include, so
# they sit in the tests directory and take its tiers (fast / gpu) like every other entry.
#
#   loop_graph_test          the looped step on the stock recording fakes (tests/arch_fakes.h):
#                            lint clean, adapter op counts, virtual KV layers, unfused router only
#                            where the loop needs it. CPU only; skips without an adapter.
#   loop_graph_fingerprint   the plugin with no adapter, and with the adapter at one pass, declares
#                            and issues exactly what the stock v2.4.1 plugin (LOOP_TEST_STOCK_REF,
#                            read from git) does, hash for hash, at TP1 / TP2 / TP4. CPU only.
#   loop_module_test         the loop's kernels and folds on a card against the reference's
#                            goldens (label gpu); skips without a card, an adapter or goldens.
#
# The adapter (alesha-pro/Looped-Qwen3.8-Flash-Next ckpt_final.safetensors) and the goldens are not
# in the tree; name them at configure (-DLOOP_TEST_ADAPTER=... -DLOOP_TEST_GOLDEN=...) or in the
# environment of the same names.
set(LOOP_TEST_ADAPTER "" CACHE FILEPATH
    "Radiance Looper tests: ckpt_final.safetensors of the looped adapter (empty: those cases skip)")
set(LOOP_TEST_GOLDEN "" CACHE PATH
    "Radiance Looper tests: the reference's golden directory (empty: loop_module_test skips)")
set(LOOP_TEST_STOCK_REF "fe12b49a" CACHE STRING
    "Radiance Looper tests: the upstream commit whose qwen4exp the fingerprint test compares with")

set(_loop_dir ${CMAKE_SOURCE_DIR}/arch/qwen4exp_fp8/loop)

# The stock arch_test compiles the plugin's source into itself (#include of qwen4exp_fp8.cpp), so it
# links the loop's source file too, and the two stream calls its fakes lack (never called there).
if(TARGET arch_test)
  target_sources(arch_test PRIVATE ${_loop_dir}/loop_adapter.cpp
                                   ${_loop_dir}/tests/arch_test_stream_stubs.cpp)
endif()
set(_loop_env "LOOP_TEST_ADAPTER=${LOOP_TEST_ADAPTER}" "LOOP_TEST_GOLDEN=${LOOP_TEST_GOLDEN}")

# ---- the graph tests: the plugin's source compiled into the test over the fakes, no core.
function(loop_graph_exe name)
  add_executable(${name} ${_loop_dir}/tests/loop_graph_test.cpp ${CMAKE_SOURCE_DIR}/core/util/rad_util.cpp)
  target_link_libraries(${name} PRIVATE radiance::abi ${CMAKE_DL_LIBS} pthread)
  target_compile_options(${name} PRIVATE -O1 -Wno-unused-function -Wno-unused-variable)
  target_compile_definitions(${name} PRIVATE LOOP_TEST_ADAPTER_DEFAULT="${LOOP_TEST_ADAPTER}")
  set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
endfunction()

loop_graph_exe(loop_graph_test)
target_sources(loop_graph_test PRIVATE ${_loop_dir}/loop_adapter.cpp)
target_include_directories(loop_graph_test PRIVATE
  ${CMAKE_SOURCE_DIR}/arch ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/core
  ${CMAKE_SOURCE_DIR}/arch/common ${CMAKE_SOURCE_DIR}/plugin/exl3import/include)
set(RAD_TEST_CPU_BUDGET_loop_graph_test 40)   # 48 layers x T 2, 3 x TP1, 2, 4 x five step kinds
rad_unit_test(loop_graph_test loop_graph_test)
set_property(TEST loop_graph_test APPEND PROPERTY ENVIRONMENT ${_loop_env})

# The stock plugin and blocks at LOOP_TEST_STOCK_REF, read from git into the build tree once a ref.
# A clone without that commit (a shallow one) has no fingerprint test.
set(_loop_stock ${CMAKE_BINARY_DIR}/loop_stock/${LOOP_TEST_STOCK_REF})
if(NOT EXISTS ${_loop_stock}/ok)
  file(REMOVE_RECURSE ${_loop_stock})
  file(MAKE_DIRECTORY ${_loop_stock})
  execute_process(COMMAND git -C ${CMAKE_SOURCE_DIR} archive -o ${_loop_stock}/stock.tar
                          ${LOOP_TEST_STOCK_REF} arch/common arch/qwen4exp_fp8/qwen4exp_fp8.cpp
                  RESULT_VARIABLE _rc OUTPUT_QUIET ERROR_QUIET)
  if(_rc EQUAL 0)
    execute_process(COMMAND ${CMAKE_COMMAND} -E tar xf stock.tar WORKING_DIRECTORY ${_loop_stock}
                    RESULT_VARIABLE _rc)
  endif()
  if(_rc EQUAL 0)
    file(MAKE_DIRECTORY ${_loop_stock}/rad_include)
    file(CREATE_LINK ${_loop_stock}/arch/common ${_loop_stock}/rad_include/arch SYMBOLIC)
    file(WRITE ${_loop_stock}/ok "")
  endif()
endif()
if(EXISTS ${_loop_stock}/ok)
  loop_graph_exe(loop_graph_test_stock)
  target_compile_definitions(loop_graph_test_stock PRIVATE LOOP_GRAPH_STOCK=1
    LOOP_GRAPH_STOCK_SRC="${_loop_stock}/arch/qwen4exp_fp8/qwen4exp_fp8.cpp")
  # Its own include root first, so <arch/...> is the stock arch/common, not this tree's.
  target_include_directories(loop_graph_test_stock BEFORE PRIVATE ${_loop_stock}/rad_include)
  target_include_directories(loop_graph_test_stock PRIVATE
    ${CMAKE_SOURCE_DIR}/tests ${CMAKE_SOURCE_DIR}/core ${CMAKE_SOURCE_DIR}/plugin/exl3import/include)
  add_test(NAME loop_graph_fingerprint
           COMMAND sh ${_loop_dir}/tests/loop_fingerprint.sh $<TARGET_FILE:loop_graph_test_stock>
                   $<TARGET_FILE:loop_graph_test> ${CMAKE_BINARY_DIR}/tmp/loop_fingerprint)
  set_tests_properties(loop_graph_fingerprint PROPERTIES LABELS unit TIMEOUT ${RAD_TEST_TIMEOUT}
                       ENVIRONMENT "${RAD_TEST_ENV};${_loop_env}")
else()
  message(STATUS "loop: no commit ${LOOP_TEST_STOCK_REF} in this clone -- loop_graph_fingerprint "
                 "is not registered")
endif()

# ---- the per-module card test: loopk's rows and libr4d's lora_shrink / lora_expand, launched
# through their rows as tests/glm_device_test does, over the plugin's own folds.
if(RAD_HIP_FOUND AND TARGET libr4d AND TARGET loopk)
  add_executable(loop_module_test ${_loop_dir}/tests/loop_module_test.cpp ${_loop_dir}/loop_adapter.cpp)
  target_link_libraries(loop_module_test PRIVATE stdc++ "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>"
                        ${CMAKE_DL_LIBS})
  set_target_properties(loop_module_test PROPERTIES ENABLE_EXPORTS ON
                        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
  target_include_directories(loop_module_test PRIVATE ${CMAKE_SOURCE_DIR}/arch/qwen4exp_fp8
                             ${CMAKE_SOURCE_DIR}/core ${CMAKE_SOURCE_DIR}/abi ${CMAKE_BINARY_DIR}/rad_include)
  target_compile_definitions(loop_module_test PRIVATE
    LOOPK_LIB="${RAD_PLUGIN_OUT}/kernels/loopk.so"
    R4D_LIB="${RAD_PLUGIN_OUT}/kernels/libr4d.so"
    LOOP_TEST_ADAPTER_DEFAULT="${LOOP_TEST_ADAPTER}"
    LOOP_TEST_GOLDEN_DEFAULT="${LOOP_TEST_GOLDEN}")
  add_dependencies(loop_module_test loopk libr4d)
  add_test(NAME loop_module_test COMMAND loop_module_test)
  set_tests_properties(loop_module_test PROPERTIES LABELS gpu SKIP_RETURN_CODE 77 RUN_SERIAL TRUE
                       TIMEOUT 300 ENVIRONMENT "${RAD_TEST_CARD_ENV};${_loop_env}")
endif()
