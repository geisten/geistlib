cmake_minimum_required(VERSION 3.16)
set(EXTRA_COMPONENT_DIRS "${CMAKE_CURRENT_LIST_DIR}/../../components")
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(geist_bitnet_check)

# The model: a synthetic BitNet b1.58 GGUF, written by the repository's
# generator at build time and flashed into the "model" partition with the
# app. main.c carries the logits a host run of this exact file gives, so the
# arguments below and those numbers change together.
set(GEIST_MODEL "${CMAKE_BINARY_DIR}/synth-bitnet.gguf")
add_custom_command(
    OUTPUT "${GEIST_MODEL}"
    COMMAND python3 "${CMAKE_CURRENT_LIST_DIR}/../../../../tools/gen_synth_gguf.py" "${GEIST_MODEL}"
            --arch bitnet-b1.58 --layers 2 --d-model 256 --heads 4 --kv-heads 2 --ffn 768
            --wtype i2_s --embd-type f16 --spm-tokenizer --seed 1234
    DEPENDS "${CMAKE_CURRENT_LIST_DIR}/../../../../tools/gen_synth_gguf.py"
    VERBATIM)
add_custom_target(geist_model ALL DEPENDS "${GEIST_MODEL}")
esptool_py_flash_to_partition(flash "model" "${GEIST_MODEL}")
add_dependencies(flash geist_model)
