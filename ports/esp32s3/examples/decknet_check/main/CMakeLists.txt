set(DATA "${CMAKE_CURRENT_LIST_DIR}/../../../../../tests/data/decknet_synth")
idf_component_register(SRCS "main.c" INCLUDE_DIRS "."
                       PRIV_INCLUDE_DIRS "${CMAKE_CURRENT_LIST_DIR}/../../../../.."
                       PRIV_REQUIRES geist esp_timer heap
                       EMBED_FILES "${DATA}/synth.gguf" "${DATA}/cur.ppm" "${DATA}/ref.ppm")
