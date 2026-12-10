# After Effects / Premiere Pro plugin (src/ae): built when AE_SDK names the SDK's Examples folder
# (Adobe's After Effects SDK, from the Adobe Developer Console; not in this repository).
#   Windows: <build>/ae/FlomfyDenoise.aex
#   macOS:   <build>/ae/FlomfyDenoise.plugin
set(AE_INC ${AE_SDK}/Headers ${AE_SDK}/Headers/SP ${AE_SDK}/Resources ${AE_SDK}/Util ${CMAKE_SOURCE_DIR}/src/ae ${CMAKE_SOURCE_DIR}/src)
set(AE_OUT ${CMAKE_BINARY_DIR}/ae)
if(WIN32)
  set(AE_RC ${CMAKE_BINARY_DIR}/ae_pipl/FlomfyDenoisePiPL.rc)
  add_custom_command(OUTPUT ${AE_RC}
    COMMAND ${CMAKE_COMMAND} -DCL=${CMAKE_CXX_COMPILER} -DPIPLTOOL=${AE_SDK}/Resources/PiPLtool.exe
            -DSDK=${AE_SDK} -DSRC=${CMAKE_SOURCE_DIR}/src/ae -DOUT=${AE_RC} -P ${CMAKE_SOURCE_DIR}/cmake/ae_pipl_win.cmake
    DEPENDS src/ae/FlomfyDenoisePiPL.r src/ae/ae_version.h cmake/ae_pipl_win.cmake
    COMMENT "PiPL")
  add_library(FlomfyDenoiseAE MODULE src/ae/ae_plugin.cpp ${AE_RC})
  target_include_directories(FlomfyDenoiseAE PRIVATE ${AE_INC} ${AE_SDK}/Headers/Win)
  target_compile_definitions(FlomfyDenoiseAE PRIVATE MSWindows WIN32 _WINDOWS)
  set_target_properties(FlomfyDenoiseAE PROPERTIES OUTPUT_NAME FlomfyDenoise SUFFIX ".aex"
    LIBRARY_OUTPUT_DIRECTORY ${AE_OUT})
  foreach(cfg Debug Release RelWithDebInfo MinSizeRel)
    string(TOUPPER ${cfg} CFG)
    set_target_properties(FlomfyDenoiseAE PROPERTIES LIBRARY_OUTPUT_DIRECTORY_${CFG} ${AE_OUT})
  endforeach()
elseif(APPLE)
  add_library(FlomfyDenoiseAE MODULE src/ae/ae_plugin.cpp)
  target_include_directories(FlomfyDenoiseAE PRIVATE ${AE_INC})
  set_target_properties(FlomfyDenoiseAE PROPERTIES OUTPUT_NAME FlomfyDenoise BUNDLE ON BUNDLE_EXTENSION plugin
    MACOSX_BUNDLE_INFO_PLIST ${CMAKE_SOURCE_DIR}/src/ae/Info.plist.in
    LIBRARY_OUTPUT_DIRECTORY ${AE_OUT})
  target_link_options(FlomfyDenoiseAE PRIVATE -Wl,-undefined,error)
  # the PiPL: Rez into Contents/Resources/FlomfyDenoise.rsrc
  set(AE_RSRC ${CMAKE_BINARY_DIR}/ae_pipl/FlomfyDenoise.rsrc)
  add_custom_command(OUTPUT ${AE_RSRC}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/ae_pipl
    COMMAND xcrun Rez -o ${AE_RSRC} -useDF -script Roman -d __MACH__ -d AE_OS_MAC
            -i ${AE_SDK}/Headers -i ${AE_SDK}/Resources -i ${CMAKE_SOURCE_DIR}/src/ae
            ${CMAKE_SOURCE_DIR}/src/ae/FlomfyDenoisePiPL.r
    DEPENDS src/ae/FlomfyDenoisePiPL.r src/ae/ae_version.h
    COMMENT "PiPL")
  target_sources(FlomfyDenoiseAE PRIVATE ${AE_RSRC})
  set_source_files_properties(${AE_RSRC} PROPERTIES MACOSX_PACKAGE_LOCATION Resources)
else()
  message(STATUS "After Effects plugin: Windows and macOS only")
  return()
endif()
target_compile_options(FlomfyDenoiseAE PRIVATE ${FD_OPT})
target_link_libraries(FlomfyDenoiseAE fd_core)
set_target_properties(FlomfyDenoiseAE PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

# a stand-in for After Effects that runs the plugin on the test clips (tools/check_ref.py --ae)
add_executable(ae_host_test tools/ae_host_test.cpp)
target_include_directories(ae_host_test PRIVATE ${AE_INC})
if(WIN32)
  target_include_directories(ae_host_test PRIVATE ${AE_SDK}/Headers/Win)
  target_compile_definitions(ae_host_test PRIVATE MSWindows WIN32 _WINDOWS)
endif()
