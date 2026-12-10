// After Effects' description of the effect (PiPL). Values from ae_version.h.
#include "AEConfig.h"
#include "AE_EffectVers.h"
#include "ae_version.h"

#ifndef AE_OS_WIN
	#include <AE_General.r>
#endif

resource 'PiPL' (16000) {
	{
		Kind { AEEffect },
		Name { FD_AE_NAME },
		Category { FD_AE_CATEGORY },
#ifdef AE_OS_WIN
	#if defined(AE_PROC_INTELx64)
		CodeWin64X86 {"EffectMain"},
	#elif defined(AE_PROC_ARM64)
		CodeWinARM64 {"EffectMain"},
	#endif
#elif defined(AE_OS_MAC)
		CodeMacIntel64 {"EffectMain"},
		CodeMacARM64 {"EffectMain"},
#endif
		AE_PiPL_Version { 2, 0 },
		AE_Effect_Spec_Version { PF_PLUG_IN_VERSION, PF_PLUG_IN_SUBVERS },
		AE_Effect_Version { FD_AE_VERSION },
		AE_Effect_Info_Flags { 0 },
		AE_Effect_Global_OutFlags { FD_AE_OUTFLAGS },
		AE_Effect_Global_OutFlags_2 { FD_AE_OUTFLAGS2 },
		AE_Effect_Match_Name { FD_AE_MATCH_NAME },
		AE_Reserved_Info { 0 },
		AE_Effect_Support_URL { FD_AE_URL }
	}
};
