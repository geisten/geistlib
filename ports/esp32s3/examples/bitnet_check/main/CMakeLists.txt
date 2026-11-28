idf_component_register(SRCS "main.c" INCLUDE_DIRS "."
                       PRIV_INCLUDE_DIRS "${CMAKE_CURRENT_LIST_DIR}/../../../../.."
                                         "${CMAKE_CURRENT_LIST_DIR}/../../../../../src/base"
                       PRIV_REQUIRES geist esp_timer heap esp_partition spi_flash)
