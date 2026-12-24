idf_component_register(SRCS main.c miskal.c INCLUDE_DIRS .
                       PRIV_REQUIRES esp_partition spi_flash esp_psram esp_timer esp_driver_usb_serial_jtag)
target_compile_options(${COMPONENT_LIB} PRIVATE -O3 -ffast-math -fno-finite-math-only)
