# The PiPL resource on Windows, as the SDK's samples make it: preprocess the .r, convert with PiPLtool,
# preprocess again into a .rc. Run with cmake -P (CL, PIPLTOOL, SDK, SRC, OUT set).
get_filename_component(dir ${OUT} DIRECTORY)
file(MAKE_DIRECTORY ${dir})
execute_process(COMMAND ${CL} /nologo /I ${SDK}/Headers /I ${SRC} /EP ${SRC}/FlomfyDenoisePiPL.r
                OUTPUT_FILE ${dir}/pipl.rr RESULT_VARIABLE r1)
execute_process(COMMAND ${PIPLTOOL} ${dir}/pipl.rr ${dir}/pipl.rrc RESULT_VARIABLE r2)
execute_process(COMMAND ${CL} /nologo /D MSWindows /EP ${dir}/pipl.rrc OUTPUT_FILE ${OUT} RESULT_VARIABLE r3)
if(r1 OR r2 OR r3)
  message(FATAL_ERROR "PiPL: ${r1} ${r2} ${r3}")
endif()
