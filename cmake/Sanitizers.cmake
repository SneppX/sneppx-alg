# Sanitizer target options for GCC and Clang toolchains.
#
# Usage:
#   include(Sanitizers)
#   target_sanitize(my_target PRIVATE address undefined)
#
# Each visibility keyword accepts one or more sanitizer names.

function(target_sanitize target)
    if(NOT TARGET "${target}")
        message(FATAL_ERROR "target_sanitize: unknown target '${target}'")
    endif()

    cmake_parse_arguments(SAN "" "" "PRIVATE;PUBLIC;INTERFACE" ${ARGN})
    if(SAN_UNPARSED_ARGUMENTS)
        message(
            FATAL_ERROR
            "target_sanitize: unknown arguments: ${SAN_UNPARSED_ARGUMENTS}"
        )
    endif()
    if(NOT SAN_PRIVATE AND NOT SAN_PUBLIC AND NOT SAN_INTERFACE)
        message(
            FATAL_ERROR
            "target_sanitize: specify PRIVATE, PUBLIC, or INTERFACE sanitizer modes"
        )
    endif()

    if(NOT CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
        message(
            STATUS
            "target_sanitize: sanitizers are unsupported by ${CMAKE_C_COMPILER_ID}; skipping"
        )
        return()
    endif()

    foreach(scope PRIVATE PUBLIC INTERFACE)
        set(modes "${SAN_${scope}}")
        if(NOT modes)
            continue()
        endif()

        set(flags "")
        foreach(mode IN LISTS modes)
            if(mode STREQUAL "address")
                list(APPEND flags "-fsanitize=address")
            elseif(mode STREQUAL "undefined")
                list(
                    APPEND
                    flags
                    "-fsanitize=undefined"
                    "-fsanitize=float-divide-by-zero"
                    "-fsanitize=float-cast-overflow"
                )
            elseif(mode STREQUAL "leak")
                list(APPEND flags "-fsanitize=leak")
            elseif(mode STREQUAL "thread")
                list(APPEND flags "-fsanitize=thread")
            elseif(mode STREQUAL "memory")
                if(NOT CMAKE_C_COMPILER_ID MATCHES "Clang")
                    message(
                        FATAL_ERROR
                        "target_sanitize: memory sanitizer requires Clang"
                    )
                endif()
                list(APPEND flags "-fsanitize=memory")
            else()
                message(
                    FATAL_ERROR
                    "target_sanitize: unknown sanitizer '${mode}'"
                )
            endif()
        endforeach()

        list(REMOVE_DUPLICATES flags)
        target_compile_options(
            ${target}
            ${scope}
            ${flags}
            -g
            -fno-omit-frame-pointer
        )
        target_link_options(${target} ${scope} ${flags})
    endforeach()
endfunction()
