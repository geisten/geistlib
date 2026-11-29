# ports/esp32s3/components/geist — geistlib as an ESP-IDF component.
#
# The source list and the -D flags come from the Makefile, so this file does
# not have to follow the library: `make print-lib-sources` names what a
# cpu_xtensa build without towers compiles. An ESP32-S3 project adds this
# directory to EXTRA_COMPONENT_DIRS and requires `geist`; docs/ESP32S3.md.

get_filename_component(GEIST_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../.." ABSOLUTE)

set(GEIST_MAKE_ARGS -s -C "${GEIST_ROOT}" TARGET=linux OPENMP=0 BACKENDS=cpu_xtensa
                    GEMM_PROVIDER=native TOWERS=0 DECKNET=1)

set(geist_srcs "shim/mman_shim.c" "${GEIST_ROOT}/src/backends/cpu_xtensa/pie_i2s.S"
               "${GEIST_ROOT}/src/backends/cpu_xtensa/pie_q8.S")
set(geist_defs "")
if(NOT CMAKE_BUILD_EARLY_EXPANSION)
    execute_process(COMMAND make ${GEIST_MAKE_ARGS} print-lib-sources
                    OUTPUT_VARIABLE geist_src_out RESULT_VARIABLE geist_rc)
    if(NOT geist_rc EQUAL 0)
        message(FATAL_ERROR "geist: `make print-lib-sources` failed in ${GEIST_ROOT}")
    endif()
    string(REGEX MATCHALL "[^\n\r ]+" geist_src_list "${geist_src_out}")
    foreach(s IN LISTS geist_src_list)
        list(APPEND geist_srcs "${GEIST_ROOT}/${s}")
    endforeach()

    execute_process(COMMAND make ${GEIST_MAKE_ARGS} print-lib-defines
                    OUTPUT_VARIABLE geist_def_out RESULT_VARIABLE geist_rc)
    if(NOT geist_rc EQUAL 0)
        message(FATAL_ERROR "geist: `make print-lib-defines` failed in ${GEIST_ROOT}")
    endif()
    string(REGEX MATCHALL "[^\n\r ]+" geist_defs "${geist_def_out}")
endif()

idf_component_register(
    SRCS ${geist_srcs}
    INCLUDE_DIRS "${GEIST_ROOT}/include"
    PRIV_INCLUDE_DIRS "shim" "${GEIST_ROOT}" "${GEIST_ROOT}/src/base" "${GEIST_ROOT}/src/quant"
                      "${GEIST_ROOT}/src/backends/common" "${GEIST_ROOT}/src/formats/gguf"
                      "${GEIST_ROOT}/src/formats/ptqtp" "${GEIST_ROOT}/src/io"
                      "${GEIST_ROOT}/src/engine" "${GEIST_ROOT}/src/sampling"
    PRIV_REQUIRES heap)

# gnu23, not c23: newlib hides the POSIX declarations the library uses behind
# the GNU dialect. The warnings are the Makefile's business, not the port's
# (newlib's int32_t is long, which trips -Wformat on every %d of a token).
target_compile_options(${COMPONENT_LIB} PRIVATE -std=gnu23 ${geist_defs} -fno-strict-aliasing
                       -w)
# gcc contracts a * b + c into the FPU's madd.s in the GNU dialect. The units
# the Makefile compiles with -ffp-contract=off keep that here.
if(NOT CMAKE_BUILD_EARLY_EXPANSION)
    execute_process(COMMAND make ${GEIST_MAKE_ARGS} print-lib-fp-strict-sources
                    OUTPUT_VARIABLE geist_strict_out RESULT_VARIABLE geist_rc)
    if(NOT geist_rc EQUAL 0)
        message(FATAL_ERROR "geist: `make print-lib-fp-strict-sources` failed in ${GEIST_ROOT}")
    endif()
    string(REGEX MATCHALL "[^\n\r ]+" geist_strict_list "${geist_strict_out}")
    foreach(s IN LISTS geist_strict_list)
        set_source_files_properties("${GEIST_ROOT}/${s}" PROPERTIES COMPILE_OPTIONS
                                    "-ffp-contract=off")
    endforeach()
endif()
# A C23 header: whoever includes <geist.h> needs the dialect too.
target_compile_options(${COMPONENT_LIB} INTERFACE -std=gnu23)
