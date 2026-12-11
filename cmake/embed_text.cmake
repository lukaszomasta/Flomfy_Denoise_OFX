# Writes a .cpp holding a text file as a C string: cmake -DIN=<file> -DOUT=<cpp> -DNAME=<symbol> -P embed_text.cmake
# (the Metal kernels are compiled from text at run time; see src/fd_metal.mm)
file(READ "${IN}" text)
string(REPLACE "\\" "\\\\" text "${text}")
string(REPLACE "\"" "\\\"" text "${text}")
string(REPLACE "\n" "\\n\"\n\"" text "${text}")
file(WRITE "${OUT}.tmp" "// generated from ${IN}: do not edit\nnamespace fd {\nextern const char* const ${NAME};\nconst char* const ${NAME} =\n\"${text}\";\n}\n")
file(COPY_FILE "${OUT}.tmp" "${OUT}" ONLY_IF_DIFFERENT)
file(REMOVE "${OUT}.tmp")
