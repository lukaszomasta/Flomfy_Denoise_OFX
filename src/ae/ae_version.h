// Shared by the plugin and its PiPL resource (FlomfyDenoisePiPL.r): plain numbers only, the PiPL compiler
// does no arithmetic. ae_plugin.cpp checks them against the SDK's flag names at compile time.
#pragma once
#define FD_AE_NAME "Flomfy Denoise"
#define FD_AE_MATCH_NAME "com.flomfy.FlomfyDenoise"  /* never change: projects find the effect by it */
#define FD_AE_CATEGORY "Flomfy"
#define FD_AE_URL "https://github.com/lukaszomasta/Flomfy_Denoise_OFX"
#define FD_AE_MAJOR 1
#define FD_AE_MINOR 0
#define FD_AE_BUG 0
#define FD_AE_BUILD 1
#define FD_AE_VERSION 525825      /* PF_VERSION(1, 0, 0, PF_Stage_RELEASE, 1) */
#define FD_AE_OUTFLAGS 0x02000002 /* DEEP_COLOR_AWARE | WIDE_TIME_INPUT */
#define FD_AE_OUTFLAGS2 0x08021400 /* SUPPORTS_SMART_RENDER | FLOAT_COLOR_AWARE | AUTOMATIC_WIDE_TIME_INPUT | SUPPORTS_THREADED_RENDERING */
